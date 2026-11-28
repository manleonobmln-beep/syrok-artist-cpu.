
import base64
import io
import os
from typing import Optional

import torch
from diffusers import StableDiffusionPipeline
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="Syrok Artist CPU")

MODEL_ID = os.getenv("MODEL_ID", "segmind/tiny-sd")
API_TOKEN = os.getenv("ARTIST_MODEL_TOKEN", "")
pipe = None


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=1000)
    width: int = Field(default=512, ge=256, le=768)
    height: int = Field(default=512, ge=256, le=768)
    seed: Optional[int] = None


@app.get("/artist/status")
def status():
    return {
        "status": "online",
        "model": MODEL_ID,
        "device": "cpu",
        "model_loaded": pipe is not None
    }


def load_pipeline():
    global pipe

    if pipe is None:
        pipe = StableDiffusionPipeline.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.float32,
            safety_checker=None
        )
        pipe = pipe.to("cpu")
        pipe.enable_attention_slicing()

    return pipe


@app.post("/artist/generate")
def generate(
    body: GenerateRequest,
    authorization: Optional[str] = Header(default=None)
):
    if API_TOKEN and authorization != f"Bearer {API_TOKEN}":
        raise HTTPException(status_code=401, detail="Unauthorized")

    try:
        generator = None

        if body.seed is not None:
            generator = torch.Generator(device="cpu").manual_seed(body.seed)

        image = load_pipeline()(
            prompt=body.prompt,
            width=body.width,
            height=body.height,
            num_inference_steps=15,
            guidance_scale=7.0,
            generator=generator
        ).images[0]

        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")

        return {
            "imageDataUrl": "data:image/png;base64," + encoded
        }

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Generation failed: {str(exc)[:300]}"
        )
      
