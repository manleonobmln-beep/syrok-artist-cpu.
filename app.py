import base64
import io
import logging
import os
import threading
import uuid
from datetime import datetime, timezone
from typing import Optional

import torch
from diffusers import StableDiffusionPipeline
from fastapi import BackgroundTasks, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("syrok_artist")

app = FastAPI(title="Syrok Artist CPU", version="1.1.0")

MODEL_ID = os.getenv("MODEL_ID", "segmind/tiny-sd")
API_TOKEN = os.getenv("ARTIST_MODEL_TOKEN", "")
DEFAULT_STEPS = int(os.getenv("ARTIST_STEPS", "8"))
MAX_IMAGE_SIDE = int(os.getenv("ARTIST_MAX_SIDE", "512"))

# Keep CPU usage predictable on small Railway instances.
CPU_THREADS = max(1, int(os.getenv("ARTIST_CPU_THREADS", "2")))
torch.set_num_threads(CPU_THREADS)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

pipe = None
pipeline_lock = threading.Lock()
generation_lock = threading.Lock()
jobs = {}
jobs_lock = threading.Lock()
MAX_STORED_JOBS = 20


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=1000)
    width: int = Field(default=256, ge=256, le=MAX_IMAGE_SIDE)
    height: int = Field(default=256, ge=256, le=MAX_IMAGE_SIDE)
    seed: Optional[int] = None
    steps: int = Field(default=DEFAULT_STEPS, ge=1, le=15)


def check_auth(authorization: Optional[str]):
    if API_TOKEN and authorization != f"Bearer {API_TOKEN}":
        raise HTTPException(status_code=401, detail="Unauthorized")


def load_pipeline():
    global pipe
    if pipe is not None:
        return pipe

    with pipeline_lock:
        if pipe is not None:
            return pipe

        logger.info("Loading model %s on CPU", MODEL_ID)
        # The published tiny-sd VAE has diffusion_pytorch_model.bin.
        # Explicitly select that official repository weight format instead of
        # first probing for a safetensors file that is absent in this revision.
        loaded = StableDiffusionPipeline.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.float32,
            use_safetensors=False,
            low_cpu_mem_usage=True,
        )
        loaded = loaded.to("cpu")
        loaded.enable_attention_slicing()
        loaded.set_progress_bar_config(disable=True)
        pipe = loaded
        logger.info("Model loaded successfully")
        return pipe


def run_generation(body: GenerateRequest):
    if not generation_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="A generation is already running. Please wait.")
    try:
        generator = None
        if body.seed is not None:
            generator = torch.Generator(device="cpu").manual_seed(body.seed)

        logger.info(
            "Generation started: %sx%s, steps=%s",
            body.width,
            body.height,
            body.steps,
        )
        model = load_pipeline()
        result = model(
            prompt=body.prompt,
            width=body.width,
            height=body.height,
            num_inference_steps=body.steps,
            guidance_scale=7.0,
            generator=generator,
        )
        image = result.images[0]
        buffer = io.BytesIO()
        image.save(buffer, format="PNG", optimize=True)
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        logger.info("Generation completed successfully")
        return "data:image/png;base64," + encoded
    finally:
        generation_lock.release()


def run_job(job_id: str, body: GenerateRequest):
    with jobs_lock:
        jobs[job_id]["status"] = "running"
        jobs[job_id]["updated_at"] = datetime.now(timezone.utc).isoformat()
    try:
        data_url = run_generation(body)
        with jobs_lock:
            jobs[job_id].update(
                status="completed",
                imageDataUrl=data_url,
                updated_at=datetime.now(timezone.utc).isoformat(),
            )
    except HTTPException as exc:
        with jobs_lock:
            jobs[job_id].update(
                status="failed",
                error=str(exc.detail),
                updated_at=datetime.now(timezone.utc).isoformat(),
            )
    except Exception as exc:
        logger.exception("Background generation failed")
        with jobs_lock:
            jobs[job_id].update(
                status="failed",
                error=f"Generation failed: {str(exc)[:300]}",
                updated_at=datetime.now(timezone.utc).isoformat(),
            )


@app.get("/artist/status")
def status():
    return {
        "status": "online",
        "model": MODEL_ID,
        "device": "cpu",
        "model_loaded": pipe is not None,
        "generation_running": generation_lock.locked(),
        "cpu_threads": CPU_THREADS,
    }


@app.post("/artist/generate")
def generate(body: GenerateRequest, authorization: Optional[str] = Header(default=None)):
    """Synchronous endpoint retained for the existing adapter integration."""
    check_auth(authorization)
    try:
        return {"imageDataUrl": run_generation(body)}
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Synchronous generation failed")
        raise HTTPException(status_code=500, detail=f"Generation failed: {str(exc)[:300]}")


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

    job_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc).isoformat()
    with jobs_lock:
        # Keep memory bounded; remove oldest completed/failed records first.
        if len(jobs) >= MAX_STORED_JOBS:
            for old_id in list(jobs):
                if jobs[old_id].get("status") in ("completed", "failed"):
                    del jobs[old_id]
                    if len(jobs) < MAX_STORED_JOBS:
                        break
        jobs[job_id] = {"status": "queued", "created_at": now, "updated_at": now}

    background_tasks.add_task(run_job, job_id, body)
    return {"job_id": job_id, "status": "queued", "status_url": f"/artist/jobs/{job_id}"}


@app.get("/artist/jobs/{job_id}")
def get_job(job_id: str, authorization: Optional[str] = Header(default=None)):
    check_auth(authorization)
    with jobs_lock:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found or expired")
        # Return a copy so callers cannot mutate the in-memory job state.
        return dict(job)
  
