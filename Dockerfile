FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1
ENV HF_HOME=/app/hf_cache
ENV HF_HUB_DISABLE_XET=1
ENV HF_HUB_DOWNLOAD_TIMEOUT=120
ENV ARTIST_MODEL_PATH=/app/models
ENV ARTIST_ENGINE_BIN=/usr/local/bin/sd
ENV ARTIST_CPU_THREADS=2
ENV ARTIST_GENERATION_TIMEOUT_SECONDS=7200

WORKDIR /app

# Build OnnxStream for CPU. MAX_SPEED is disabled to keep build-time RAM lower.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake git ca-certificates libarchive-tools \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

RUN git clone --depth=1 https://github.com/vitoplantamura/OnnxStream.git /tmp/OnnxStream \
    # OnnxStream's generic read_file rejects a zero-byte calibration file. Skip
    # reading range_data on the first calibration pass; the decoder writes it.
    && sed -i 's/^                    model.read_range_data(/                    if (!g_main_args.m_decoder_calibrate) model.read_range_data(/' /tmp/OnnxStream/src/sd.cpp \
    && cmake -S /tmp/OnnxStream/src -B /tmp/OnnxStream/build -DMAX_SPEED=ON \
    && cmake --build /tmp/OnnxStream/build --config Release --parallel 1 \
    && install -m 0755 /tmp/OnnxStream/build/sd /usr/local/bin/sd \
    && rm -rf /tmp/OnnxStream

# Disable Xet downloads: this model's public Xet token endpoint rate-limited the
# shared CI IP. Limit parallel transfers to reduce pressure on the public Hub.
RUN python -c "from huggingface_hub import snapshot_download; snapshot_download('vitoplantamura/stable-diffusion-1.5-onnxstream', local_dir='/app/models', allow_patterns=['text_encoder_fp32/**','tokenizer/**','unet_fp16/**','vae_decoder_qu8/**'], max_workers=2)" \
    && mkdir -p /app/models/vae_decoder_qu8 \
    && : > /app/models/vae_decoder_qu8/range_data.txt

COPY app.py artist.html image_checks.py character_memory.py ./
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-8080}"]
