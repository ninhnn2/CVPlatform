# One image for the API server, the Celery worker and the MLflow server.
FROM node:22-slim AS ui
WORKDIR /ui
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PYTHONPATH=/app TORCH_HOME=/app/storage/cache/torch
# libgl1: Ultralytics depends on the non-headless OpenCV wheel, which links against libGL.
# apt over HTTPS: some networks block plain-HTTP Debian mirrors (403 / connection reset).
RUN sed -i 's,http://deb.debian.org,https://deb.debian.org,g' /etc/apt/sources.list.d/debian.sources \
 && apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 libgl1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
# The PyPI Linux wheels of torch bundle the CUDA runtime; the host only needs the NVIDIA
# driver and the NVIDIA Container Toolkit. Set TORCH_INDEX to pick a specific CUDA build.
ARG TORCH_INDEX=""
COPY training_engine/requirements.txt training_engine/requirements.txt
COPY backend/requirements.txt backend/requirements.txt
COPY ai_providers/requirements.txt ai_providers/requirements.txt
RUN pip install torch torchvision ${TORCH_INDEX:+--index-url $TORCH_INDEX} \
 && pip install -r training_engine/requirements.txt -r backend/requirements.txt -r ai_providers/requirements.txt
COPY training_engine training_engine
COPY ai_providers ai_providers
COPY backend backend
COPY workers workers
COPY --from=ui /ui/dist frontend/dist
EXPOSE 8000
CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
