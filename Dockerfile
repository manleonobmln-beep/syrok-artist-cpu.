FROM python:3.11-slim

# Keep the model baked into the image, but make the build-time model selectable.
# On Railway, define matching service variables MODEL_ID / MODEL_REVISION;
# these ARG declarations make them available during the Docker build.
ARG MODEL_ID=IDKiro/sdxs-512-dreamshaper
ARG MODEL_REVISION=76f720262bb051da75666b22c902a78c8e16c763

ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1
ENV HF_HOME=/app/hf_cache
ENV MODEL_ID=${MODEL_ID}
ENV MODEL_REVISION=${MODEL_REVISION}

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    git libgomp1 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Pre-download the same model that the application will load at runtime.
# The component allow-list matches the Stable Diffusion pipeline layout used
# by this service and avoids copying unrelated repository files into the image.
RUN python -c "import os; from huggingface_hub import snapshot_download; snapshot_download(os.environ['MODEL_ID'], revision=os.environ.get('MODEL_REVISION') or None, allow_patterns=['model_index.json','scheduler/*','tokenizer/*','text_encoder/config.json','text_encoder/model.safetensors','unet/config.json','unet/diffusion_pytorch_model.safetensors','vae/config.json','vae/diffusion_pytorch_model.safetensors','feature_extractor/*'])"

COPY app.py image_checks.py prompt_utils.py ./
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-8000}"]
