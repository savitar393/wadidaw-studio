FROM node:24-bookworm-slim AS frontend
WORKDIR /build
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim-bookworm AS backend
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=2 \
    TOKENIZERS_PARALLELISM=false
WORKDIR /app
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 libsndfile1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --uid 10001 --no-create-home --home-dir /app studio \
    && install -d -o studio -g studio data/cache outputs outputs/production
COPY requirements.txt ./
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        torch==2.14.1 torchaudio==2.11.0 \
    && python -m pip install --no-cache-dir -r requirements.txt \
    && python -m pip check
COPY wadidaw/ wadidaw/
COPY data/splits/ data/splits/
USER studio

FROM backend AS test
ENV HF_HUB_OFFLINE=1
COPY scripts/ scripts/
COPY configs/ configs/
COPY data/prompts/ data/prompts/
COPY notebooks/3_train_eq_3band.ipynb notebooks/4_train_panning.ipynb notebooks/
CMD ["python", "-m", "unittest", "discover", "-s", "scripts", "-p", "test_*.py"]

FROM backend AS runtime
ENV HF_HUB_OFFLINE=1 \
    WADIDAW_GAIN_MODEL_CACHE_SIZE=1
COPY --from=frontend /build/dist/ frontend/dist/
EXPOSE 8000
CMD ["uvicorn", "wadidaw.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
