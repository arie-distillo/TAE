# Fallback build for TAE — use only if the Railpack build (railpack.json + railway.json)
# is too slow or does not carry the weights into the image.  To switch: in the Railway
# service set RAILWAY_DOCKERFILE_PATH=deploy/Dockerfile (or builder DOCKERFILE in
# railway.json).  Layer order keeps the ~5.5 GB weights layer cached across code changes.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg libimage-exiftool-perl git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 1. dependencies (change rarely)
COPY requirements.txt .
RUN pip install -r requirements.txt

# 2. model weights: only config.py decides the model IDs, so only it is copied here
COPY src/config.py src/config.py
COPY deploy/prefetch_models.py deploy/prefetch_models.py
RUN python deploy/prefetch_models.py

# 3. code (changes often; small layer)
COPY src/ src/
COPY tools/ tools/

WORKDIR /app/src
CMD ["python", "main.py"]
