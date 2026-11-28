import base64
import io
import os
import logging
from typing import Optional

import gradio as gr
import spaces
import torch
from diffusers import StableDiffusionPipeline, EulerAncestralDiscreteScheduler

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
log = logging.getLogger("syrok-artist-zerogpu")

MODEL_ID = os.getenv("MODEL_ID", "stable-diffusion-v1-5/stable-diffusion-v1-5")
ARTIST_API_TOKEN = os.getenv("ARTIST_API_TOKEN", "")
PIPE = None

# ZeroGPU requires the model to be initialized at module scope.
# The ZeroGPU runtime provides CUDA emulation during Space startup.
try:
    log.info("Loading model %s", MODEL_ID)
    PIPE = StableDiffusionPipeline.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16,
        use_safetensors=True,
    )
    PIPE.scheduler = EulerAncestralDiscreteScheduler.from_config(PIPE.scheduler.config)
    PIPE.enable_attention_slicing()
    PIPE.enable_vae_slicing()
    PIPE.to("cuda")
    log.info("Model loaded.")
except Exception:
    log.exception("Model initialization failed.")
    PIPE = None


@spaces.GPU(duration=120)
def generate_image(api_token: str, prompt: str, width: int = 512, height: int = 512,
                   seed: Optional[int] = None):
    if ARTIST_API_TOKEN and api_token != ARTIST_API_TOKEN:
        raise gr.Error("Invalid API token.")
    if not ARTIST_API_TOKEN:
        raise gr.Error("Space owner has not configured ARTIST_API_TOKEN secret.")
    if not prompt or not prompt.strip():
        raise gr.Error("Prompt is required.")
    if width not in (512, 768, 1024) or height not in (512, 768, 1024):
        raise gr.Error("Width and height must be 512, 768, or 1024.")
    if PIPE is None:
        raise gr.Error("Image model failed to load. Check Space logs.")

    generator = torch.Generator(device="cuda")
    if seed is not None:
        generator.manual_seed(int(seed))

    try:
        result = PIPE(
            prompt=prompt.strip(),
            width=int(width),
            height=int(height),
            num_inference_steps=25,
            guidance_scale=7.0,
            generator=generator,
        )
        image = result.images[0]
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        data = base64.b64encode(buf.getvalue()).decode("ascii")
        return "data:image/png;base64," + data
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        raise gr.Error("GPU memory error. Try 512x512.")
    except Exception as exc:
        log.exception("Generation failed")
        raise gr.Error(f"Generation failed: {type(exc).__name__}")


def health():
    return {
        "ok": PIPE is not None,
        "service": "syrok-artist-zerogpu",
        "model_id": MODEL_ID,
        "model_loaded": PIPE is not None,
        "gpu_runtime": "Hugging Face ZeroGPU",
    }


with gr.Blocks(title="Syrok Artist") as demo:
    gr.Markdown("# Syrok Artist")
    gr.Markdown("Тестовый генератор изображений. API-токен не публикуйте и не отправляйте в чат.")
    token = gr.Textbox(label="API token", type="password")
    prompt = gr.Textbox(label="Prompt", lines=3, placeholder="Describe the image...")
    with gr.Row():
        width = gr.Dropdown([512, 768, 1024], value=512, label="Width")
        height = gr.Dropdown([512, 768, 1024], value=512, label="Height")
        seed = gr.Number(value=1234, precision=0, label="Seed")
    output = gr.Textbox(label="Image data URL (API output)", lines=2)
    run = gr.Button("Generate")
    run.click(
        fn=generate_image,
        inputs=[token, prompt, width, height, seed],
        outputs=output,
        api_name="generate",
    )
    gr.Markdown("Для интеграции Railway использует API endpoint `generate`. Не вставляйте секретный токен в публичные сообщения.")


demo.queue(default_concurrency_limit=1).launch()
