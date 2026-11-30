FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1
ENV HF_HOME=/app/hf_cache
ENV ARTIST_MODEL_PATH=/app/models
ENV ARTIST_ENGINE_BIN=/usr/local/bin/sd
ENV ARTIST_CPU_THREADS=2
ENV ARTIST_GENERATION_TIMEOUT_SECONDS=7200

WORKDIR /app

# Build OnnxStream for CPU. MAX_SPEED is disabled to keep build-time RAM lower.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

RUN git clone --depth=1 https://github.com/vitoplantamura/OnnxStream.git /tmp/OnnxStream \
    && cmake -S /tmp/OnnxStream/src -B /tmp/OnnxStream/build -DMAX_SPEED=OFF \
    && cmake --build /tmp/OnnxStream/build --config Release --parallel 1 \
    && install -m 0755 /tmp/OnnxStream/build/sd /usr/local/bin/sd \
    && rm -rf /tmp/OnnxStream

# Download only the SD 1.5 components used by the low-memory CPU path.
# The quantized VAE range file is initialized empty and calibrated on first use.
RUN python -c "from huggingface_hub import snapshot_download; snapshot_download('vitoplantamura/stable-diffusion-1.5-onnxstream', local_dir='/app/models', allow_patterns=['text_encoder_fp32/**','tokenizer/**','unet_fp16/**','vae_decoder_qu8/**'])" \
    && mkdir -p /app/models/vae_decoder_qu8 \
    && printf '\\n' > /app/models/vae_decoder_qu8/range_data.txt

COPY app.py image_checks.py ./
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-8080}"]
