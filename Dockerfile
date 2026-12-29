        # Minimal non-root container for Sentinel Stage 1 verification and tests
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN groupadd --system sentinel && useradd --system --gid sentinel --home /app sentinel

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=sentinel:sentinel . .

USER sentinel

CMD ["python", "-m", "pytest"]
