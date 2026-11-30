import base64
import html
import io
import logging
import os
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Literal, Optional

import torch
from diffusers import StableDiffusionPipeline
from fastapi import BackgroundTasks, FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, Field, field_validator

from image_checks import ImageValidationError, images_differ, validate_image
from prompt_utils import CLIP_USABLE_TOKENS, compress_prompt

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("syrok_artist")

app = FastAPI(title="Syrok Artist CPU", version="2.0.0")

# SDXS-512-DreamShaper: a Stable Diffusion 1.x model distilled to ONE denoising
# step (open weights, CreativeML OpenRAIL++ licence, no API key). Weights are
# loaded as bfloat16, which is what makes it fit in roughly 1.1 GB of RAM.
MODEL_ID = os.getenv("MODEL_ID", "IDKiro/sdxs-512-dreamshaper")
MODEL_REVISION = os.getenv("MODEL_REVISION", "76f720262bb051da75666b22c902a78c8e16c763") or None
API_TOKEN = os.getenv("ARTIST_MODEL_TOKEN", "")
MAX_IMAGE_SIDE = int(os.getenv("ARTIST_MAX_SIDE", "512"))
MIN_IMAGE_SIDE = 256
CPU_THREADS = max(1, int(os.getenv("ARTIST_CPU_THREADS", "2")))
# Measured: ~1.06 GB resident after load + generation at 512x512 (bf16).
MIN_MEMORY_MB = int(os.getenv("ARTIST_MIN_MEMORY_MB", "1300"))
PRELOAD = os.getenv("ARTIST_PRELOAD", "0") == "1"
MAX_STORED_JOBS = 20
JPEG_QUALITY = 92
WEBP_QUALITY = 90

torch.set_num_threads(CPU_THREADS)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

pipe = None
pipeline_lock = threading.Lock()
load_state = {"state": "not_loaded", "error": None, "seconds": None}
generation_lock = threading.Lock()
jobs = {}
jobs_lock = threading.Lock()
test_batch = {"ids": []}

# The model is distilled for a single step; more steps with this scheduler
# measurably degrade the picture (checked: 2 and 4 steps give blurry mush).
MODEL_STEPS = 1

TEST_PROMPTS = [
    {
        "name": "fox",
        "prompt": "a red fox sitting in a snowy forest, soft morning light, detailed illustration",
        "seed": 1,
    },
    {
        "name": "cabin",
        "prompt": "a cozy wooden cabin on a mountain lake at sunset, warm light, reflections, digital painting",
        "seed": 2,
    },
]


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=4000)
    width: int = Field(default=512, ge=MIN_IMAGE_SIDE, le=MAX_IMAGE_SIDE)
    height: int = Field(default=512, ge=MIN_IMAGE_SIDE, le=MAX_IMAGE_SIDE)
    seed: Optional[int] = Field(default=None, ge=0, le=2**32 - 1)
    # Accepted for compatibility. The model is a 1-step model, see MODEL_STEPS.
    steps: int = Field(default=1, ge=1, le=8)
    # Optional extension: output container. PNG stays the default.
    format: Literal["png", "jpeg", "webp"] = "png"

    @field_validator("width", "height")
    @classmethod
    def multiple_of_8(cls, v: int) -> int:
        if v % 8:
            raise ValueError("must be a multiple of 8")
        return v


def now_iso():
    return datetime.now(timezone.utc).isoformat()


def check_auth(authorization: Optional[str]):
    if API_TOKEN and authorization != f"Bearer {API_TOKEN}":
        raise HTTPException(status_code=401, detail="Unauthorized")


def memory_limit_mb() -> Optional[int]:
    """Container memory limit from cgroups (v2, then v1); None when unlimited/unknown."""
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            raw = open(path).read().strip()
        except OSError:
            continue
        if raw.isdigit() and int(raw) < 1 << 50:
            return int(raw) // (1024 * 1024)
    # Railway metrics show this test service is capped at 1 GiB. Some
    # container runtimes expose an unreadable/unlimited cgroup value, so use
    # the explicitly configured fallback rather than attempting an OOM load.
    fallback = os.getenv("ARTIST_MEMORY_LIMIT_MB", "1024")
    try:
        value = int(fallback)
        return value if value > 0 else None
    except ValueError:
        return None


def memory_problem() -> Optional[str]:
    limit = memory_limit_mb()
    if limit is not None and limit < MIN_MEMORY_MB:
        return (
            f"Not enough memory for real image generation: container limit is {limit} MB, "
            f"model {MODEL_ID} needs about {MIN_MEMORY_MB} MB (bf16 weights ~0.9 GB plus activations). "
            f"Raise the service memory limit to at least 2 GB, or set MODEL_ID to a smaller model."
        )
    return None


def load_pipeline():
    global pipe
    if pipe is not None:
        return pipe

    with pipeline_lock:
        if pipe is not None:
            return pipe

        problem = memory_problem()
        if problem:
            load_state.update(state="insufficient_memory", error=problem)
            raise RuntimeError(problem)

        load_state.update(state="loading", error=None)
        started = time.time()
        try:
            logger.info("Loading model %s on CPU (bfloat16)", MODEL_ID)
            loaded = StableDiffusionPipeline.from_pretrained(
                MODEL_ID,
                revision=MODEL_REVISION,
                torch_dtype=torch.bfloat16,
                safety_checker=None,
                requires_safety_checker=False,
                low_cpu_mem_usage=True,
            )
            loaded = loaded.to("cpu")
            loaded.set_progress_bar_config(disable=True)
        except Exception as exc:
            load_state.update(state="failed", error=f"Model load failed: {str(exc)[:300]}")
            raise
        pipe = loaded
        load_state.update(state="loaded", error=None, seconds=round(time.time() - started, 1))
        logger.info("Model loaded in %.1fs", load_state["seconds"])
        return pipe


def count_tokens_fn(model):
    tok = model.tokenizer
    return lambda text: len(tok(text, add_special_tokens=False).input_ids)


def encode_image(image, fmt: str) -> bytes:
    buffer = io.BytesIO()
    if fmt == "png":
        image.save(buffer, format="PNG", optimize=True)
    elif fmt == "jpeg":
        image.convert("RGB").save(buffer, format="JPEG", quality=JPEG_QUALITY)
    else:
        image.convert("RGB").save(buffer, format="WEBP", quality=WEBP_QUALITY)
    return buffer.getvalue()


def generate_image(body: GenerateRequest) -> dict:
    """Run the model and validate the output. No locking: callers hold generation_lock."""
    model = load_pipeline()
    started = time.time()

    prompt_info = compress_prompt(body.prompt, count_tokens_fn(model), CLIP_USABLE_TOKENS)
    seed = body.seed if body.seed is not None else int.from_bytes(os.urandom(4), "big")
    generator = torch.Generator(device="cpu").manual_seed(seed)

    logger.info(
        "Generation started: %sx%s, format=%s, seed=%s, prompt_tokens=%s->%s",
        body.width, body.height, body.format, seed,
        prompt_info["original_tokens"], prompt_info["final_tokens"],
    )
    result = model(
        prompt=prompt_info["prompt"],
        width=body.width,
        height=body.height,
        num_inference_steps=MODEL_STEPS,
        guidance_scale=0.0,
        generator=generator,
    )
    data = encode_image(result.images[0], body.format)
    validation = validate_image(data, body.format, (body.width, body.height))
    seconds = round(time.time() - started, 2)
    logger.info("Generation completed and validated in %.2fs", seconds)
    return {
        "data": data,
        "mime_type": validation["mime_type"],
        "width": body.width,
        "height": body.height,
        "seed": seed,
        "steps_requested": body.steps,
        "steps_used": MODEL_STEPS,
        "prompt_used": prompt_info["prompt"],
        "prompt_info": {k: prompt_info[k] for k in ("original_tokens", "final_tokens", "changed", "dropped", "truncated")},
        "validation": validation,
        "seconds": seconds,
    }


def to_data_url(res: dict) -> str:
    return f"data:{res['mime_type']};base64," + base64.b64encode(res["data"]).decode("ascii")


def store_result(job_id: str, res: dict):
    with jobs_lock:
        jobs[job_id].update(
            status="completed",
            _data=res["data"],
            mime_type=res["mime_type"],
            width=res["width"],
            height=res["height"],
            seed=res["seed"],
            steps_requested=res["steps_requested"],
            steps_used=res["steps_used"],
            prompt_used=res["prompt_used"],
            prompt_info=res["prompt_info"],
            validation=res["validation"],
            seconds=res["seconds"],
            updated_at=now_iso(),
        )


def new_job(kind: str = "generate") -> str:
    job_id = str(uuid.uuid4())
    now = now_iso()
    with jobs_lock:
        if len(jobs) >= MAX_STORED_JOBS:
            keep = set(test_batch["ids"])
            for old_id in list(jobs):
                if old_id in keep:
                    continue
                if jobs[old_id].get("status") in ("completed", "failed"):
                    del jobs[old_id]
                    if len(jobs) < MAX_STORED_JOBS:
                        break
        jobs[job_id] = {"status": "queued", "kind": kind, "created_at": now, "updated_at": now}
    return job_id


def fail_job(job_id: str, message: str):
    with jobs_lock:
        jobs[job_id].update(status="failed", error=message, updated_at=now_iso())


def run_job(job_id: str, body: GenerateRequest):
    if not generation_lock.acquire(blocking=False):
        fail_job(job_id, "A generation is already running. Please wait.")
        return
    try:
        with jobs_lock:
            jobs[job_id].update(status="running", updated_at=now_iso())
        store_result(job_id, generate_image(body))
    except ImageValidationError as exc:
        logger.error("Generated image failed validation: %s", exc)
        fail_job(job_id, f"Generated image failed validation: {exc}")
    except Exception as exc:
        logger.exception("Background generation failed")
        fail_job(job_id, str(exc)[:300] if isinstance(exc, RuntimeError) else f"Generation failed: {str(exc)[:300]}")
    finally:
        generation_lock.release()


def public_base(request: Request) -> str:
    proto = request.headers.get("x-forwarded-proto") or request.url.scheme
    host = request.headers.get("x-forwarded-host") or request.headers.get("host") or request.url.netloc
    return f"{proto}://{host}"


def job_view(job_id: str, job: dict, base: str = "") -> dict:
    view = {k: v for k, v in job.items() if not k.startswith("_")}
    view["job_id"] = job_id
    if job.get("status") == "completed":
        data_url = to_data_url({"data": job["_data"], "mime_type": job["mime_type"]})
        view["image_data_url"] = data_url
        view["imageDataUrl"] = data_url  # name used by the existing adapter
        view["image_url"] = f"{base}/artist/images/{job_id}"
    return view


@app.on_event("startup")
def preload_model():
    if not PRELOAD:
        return

    def _load():
        try:
            load_pipeline()
        except Exception as exc:
            logger.error("Model preload failed: %s", exc)

    threading.Thread(target=_load, name="preload", daemon=True).start()


@app.get("/artist/status")
def status():
    limit = memory_limit_mb()
    return {
        "status": "online",
        "model": MODEL_ID,
        "device": "cpu",
        "dtype": "bfloat16",
        "model_state": load_state["state"],
        "model_error": load_state["error"],
        "model_loaded": pipe is not None,
        "model_load_seconds": load_state["seconds"],
        "generation_running": generation_lock.locked(),
        "cpu_threads": CPU_THREADS,
        "cpu_count": os.cpu_count(),
        "memory_limit_mb": limit,
        "memory_required_mb": MIN_MEMORY_MB,
        "memory_ok": limit is None or limit >= MIN_MEMORY_MB,
        "max_side": MAX_IMAGE_SIDE,
        "model_steps": MODEL_STEPS,
        "clip_token_budget": CLIP_USABLE_TOKENS,
        "mode": "real_generation" if pipe is not None else "api_only",
        "generation_ready": pipe is not None,
        "generation_blocked_reason": memory_problem() if pipe is None else None,
        "safety_checker": False,
    }


@app.post("/artist/generate")
def generate(body: GenerateRequest, authorization: Optional[str] = Header(default=None)):
    """Synchronous endpoint retained for the existing adapter integration."""
    check_auth(authorization)
    if not generation_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="A generation is already running. Please wait.")
    try:
        res = generate_image(body)
        data_url = to_data_url(res)
        return {
            "imageDataUrl": data_url,
            "image_data_url": data_url,
            "mime_type": res["mime_type"],
            "width": res["width"],
            "height": res["height"],
            "seed": res["seed"],
            "steps_used": res["steps_used"],
            "prompt_info": res["prompt_info"],
            "validation": res["validation"],
        }
    except ImageValidationError as exc:
        raise HTTPException(status_code=502, detail=f"Generated image failed validation: {exc}")
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)[:400])
    except Exception as exc:
        logger.exception("Synchronous generation failed")
        raise HTTPException(status_code=500, detail=f"Generation failed: {str(exc)[:300]}")
    finally:
        generation_lock.release()


@app.post("/artist/generate-async", status_code=202)
def generate_async(
    body: GenerateRequest,
    background_tasks: BackgroundTasks,
    authorization: Optional[str] = Header(default=None),
):
    """Start one CPU generation and return immediately with a job ID."""
    check_auth(authorization)
    if generation_lock.locked():
        raise HTTPException(status_code=409, detail="A generation is already running. Please wait.")
    job_id = new_job()
    background_tasks.add_task(run_job, job_id, body)
    return {"job_id": job_id, "status": "queued", "status_url": f"/artist/jobs/{job_id}"}


@app.get("/artist/jobs/{job_id}")
def get_job(job_id: str, request: Request, authorization: Optional[str] = Header(default=None)):
    check_auth(authorization)
    with jobs_lock:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found or expired")
        return job_view(job_id, job, public_base(request))


@app.get("/artist/images/{job_id}")
def get_image(job_id: str, authorization: Optional[str] = Header(default=None)):
    """The generated file itself (PNG/JPEG/WebP), usable directly in an <img> tag."""
    check_auth(authorization)
    with jobs_lock:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found or expired")
        if job.get("status") != "completed":
            raise HTTPException(status_code=409, detail=f"Job is {job.get('status')}")
        data, mime = job["_data"], job["mime_type"]
    return Response(content=data, media_type=mime)


def run_test_batch(request: Request) -> dict:
    """Generate the two fixed test images one after the other and verify they differ."""
    if not generation_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="A generation is already running. Please wait.")
    base = public_base(request)
    items, raw, ids = [], [], []
    try:
        for spec in TEST_PROMPTS:
            job_id = new_job("test")
            ids.append(job_id)
            body = GenerateRequest(prompt=spec["prompt"], seed=spec["seed"], width=512, height=512)
            try:
                with jobs_lock:
                    jobs[job_id]["status"] = "running"
                res = generate_image(body)
                store_result(job_id, res)
                raw.append(res["data"])
                with jobs_lock:
                    items.append({**job_view(job_id, jobs[job_id], base), "name": spec["name"], "prompt": spec["prompt"]})
            except Exception as exc:
                logger.exception("Test image %s failed", spec["name"])
                msg = str(exc)[:300]
                fail_job(job_id, msg)
                items.append({"job_id": job_id, "name": spec["name"], "prompt": spec["prompt"], "status": "failed", "error": msg})
    finally:
        generation_lock.release()
        test_batch["ids"] = ids

    difference = images_differ(raw[0], raw[1]) if len(raw) == 2 else None
    distinct = difference is not None and difference > 15.0
    return {
        "ok": len(raw) == 2 and distinct,
        "images_differ": distinct,
        "mean_pixel_difference": None if difference is None else round(difference, 1),
        "images": items,
    }


@app.get("/artist/test-images")
def test_images(request: Request, authorization: Optional[str] = Header(default=None)):
    """Create 2 different test images with clear prompts; returns links, validation and previews."""
    check_auth(authorization)
    return run_test_batch(request)


@app.get("/artist/test-images/preview", response_class=HTMLResponse)
def test_images_preview(request: Request, authorization: Optional[str] = Header(default=None)):
    check_auth(authorization)
    result = run_test_batch(request)
    cards = []
    for item in result["images"]:
        if item.get("status") == "completed":
            v = item["validation"]
            cards.append(
                f"<figure><img src='{item['image_data_url']}' width='384'>"
                f"<figcaption><b>{html.escape(item['name'])}</b>: {html.escape(item['prompt'])}<br>"
                f"{v['format']} {v['width']}x{v['height']}, {v['bytes']//1024} KB, std={v['gray_std']}, "
                f"corr={v['neighbor_correlation']}, {item['seconds']}s<br>"
                f"<a href='{item['image_url']}'>{item['image_url']}</a></figcaption></figure>"
            )
        else:
            cards.append(f"<figure><b>{html.escape(item['name'])}</b> failed: {html.escape(item.get('error', ''))}</figure>")
    page = (
        "<!doctype html><meta charset='utf-8'><title>Syrok Artist CPU test</title>"
        "<body style='font-family:sans-serif;margin:24px'>"
        f"<h2>Test images: ok={result['ok']}, mean pixel difference={result['mean_pixel_difference']}</h2>"
        f"<div style='display:flex;gap:24px;flex-wrap:wrap'>{''.join(cards)}</div></body>"
    )
    return HTMLResponse(page)
