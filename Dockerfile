# Multi-stage Dockerfile: FastAPI serves the built React (Vite) SOC app (CPU PyTorch)
FROM node:20-alpine AS frontend-build
WORKDIR /frontend
COPY frontend/package.json frontend/vite.config.ts frontend/tsconfig.json frontend/tailwind.config.js frontend/postcss.config.js frontend/index.html ./
RUN npm install --fetch-retries=5 --fetch-retry-mintimeout=2000
COPY frontend/src ./src
RUN npm run build

FROM python:3.12-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 ffmpeg \
    && rm -rf /var/lib/apt/lists/*

RUN groupadd --system sentinel && useradd --system --gid sentinel --home /app sentinel

# Install lightweight CPU-only PyTorch wheels first so Linux builds stay small & fast
RUN pip install --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cpu \
    torch torchvision

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=sentinel:sentinel . .
COPY --from=frontend-build --chown=sentinel:sentinel /frontend/dist ./frontend/dist

USER sentinel

EXPOSE 8000
CMD ["python", "-m", "uvicorn", "sentinel.app.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
