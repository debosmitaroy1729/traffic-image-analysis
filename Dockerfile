FROM python:3.11-slim

# OpenCV runtime libs + curl for Node setup
RUN apt-get update && apt-get install -y \
    libgl1 libglib2.0-0 libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

# Node 20 for the frontend build
RUN curl -fsSL https://deb.nodesource.com/setup_20.x | bash - \
    && apt-get install -y nodejs \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# ── Python dependencies (CPU torch; no CUDA on Railway free tier) ──────────
COPY requirements.txt .
RUN pip install --no-cache-dir \
    torch torchvision --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r requirements.txt

# Install the tva package in editable mode
COPY pyproject.toml .
COPY src/ src/
RUN pip install --no-cache-dir -e .

# ── Frontend build ──────────────────────────────────────────────────────────
COPY frontend/package.json frontend/package-lock.json* frontend/
RUN cd frontend && npm ci --prefer-offline

COPY frontend/ frontend/
RUN cd frontend && npm run build
# frontend/dist/ is now ready to be served by FastAPI

# ── Backend source ──────────────────────────────────────────────────────────
COPY api/ api/
COPY data/ data/
COPY config/ config/
COPY scripts/ scripts/

RUN chmod +x scripts/start.sh

# Model weights and DB are written to these paths at runtime.
# Mount a Railway volume at /app/outputs and /app/models/weights to persist them.
RUN mkdir -p outputs models/weights .cache uploads

EXPOSE 8000
CMD ["scripts/start.sh"]
