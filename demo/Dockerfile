FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    DEMO_SERVER_NAME=0.0.0.0 \
    DEMO_SERVER_PORT=7860 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    HF_HOME=/home/user/.cache/huggingface

RUN useradd --create-home --uid 1000 user
WORKDIR /home/user/app

COPY --chown=user:user requirements/demo.txt ./requirements-demo.txt
RUN python -m pip install --upgrade pip && \
    python -m pip install -r requirements-demo.txt

COPY --chown=user:user demo ./demo
USER user

# Download the public frozen encoder at build time. The three project
# checkpoints are already contained in demo/models and verified by SHA-256.
RUN python -c "from transformers import TFViTModel; TFViTModel.from_pretrained('google/vit-base-patch16-224-in21k')"

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=10s --start-period=90s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/api/health', timeout=5)" || exit 1

CMD ["python", "-m", "demo.server"]
