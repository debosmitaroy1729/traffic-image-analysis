#!/usr/bin/env bash
set -e

echo "==> Downloading model weights (skipped if already present)..."
python scripts/download_models.py

echo "==> Starting VERDICT backend on port ${PORT:-8000}..."
exec uvicorn api.main:app --host 0.0.0.0 --port "${PORT:-8000}"
