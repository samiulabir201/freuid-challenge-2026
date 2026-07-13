# Reproducibility image for The FREUID Challenge 2026.
# Organizers run it in a no-network sandbox:
#   docker run --rm --network none --gpus all \
#       -v /path/to/test/images:/data:ro -v "$PWD/submissions":/submissions \
#       freuid:latest
# Contract: images mounted flat at /data (no CSV); write /submissions/submission.csv;
# ALL weights baked in; no network; finish < 6h on one A100.

FROM pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    TORCH_HOME=/opt/torch \
    HF_HOME=/opt/hf

WORKDIR /app

# System libs for opencv
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 && \
    rm -rf /var/lib/apt/lists/*

# Python deps first (layer cache)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Source + packaging
COPY pyproject.toml README.md ./
COPY src/ ./src/
COPY configs/ ./configs/
RUN pip install --no-cache-dir -e .

# --- Baked weights (REQUIRED: no network at runtime) ---
# Put final checkpoint(s) AND any pretrained backbone caches here at build time so
# timm.create_model(pretrained=...) never needs the network. See models/README.md.
COPY models/ /app/models/
# If your backbone downloads via torch/hf hubs, also COPY the pre-populated caches:
# COPY .cache/torch /opt/torch
# COPY .cache/hf    /opt/hf

COPY docker/entrypoint.sh /app/entrypoint.sh
RUN chmod +x /app/entrypoint.sh

# VARIANT selects a documented inference-time behavior (see README); default plain.
ENV VARIANT=plain \
    FREUID_CONFIG=/app/configs/baseline.yaml \
    FREUID_WEIGHTS=/app/models/best.pt \
    DATA_DIR=/data \
    OUT_CSV=/submissions/submission.csv

ENTRYPOINT ["/app/entrypoint.sh"]
