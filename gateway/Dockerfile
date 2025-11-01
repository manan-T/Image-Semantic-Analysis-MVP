FROM python:3.11-slim

# --- Runtime basics ---
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# System deps (just in case); slim works fine without build tools for these wheels
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
 && rm -rf /var/lib/apt/lists/*

# --- Python deps ---
COPY requirements.txt .
RUN pip install -r requirements.txt

# --- App code ---
COPY app.py .

EXPOSE 8001
# Uvicorn with a couple of sensible workers for I/O bound service
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8001"]
