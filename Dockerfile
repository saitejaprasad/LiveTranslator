# ── Stage 1: Build React frontend ────────────────────────────────────────────
FROM node:20-slim AS frontend-builder
WORKDIR /app/frontend
COPY frontend/package.json ./
RUN npm install
COPY frontend/ ./
RUN npm run build

# ── Stage 2: Python ML backend ────────────────────────────────────────────────
FROM python:3.11-slim

# System deps for PyTorch + sentencepiece
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app/backend

# Install Python deps
COPY backend/requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Copy backend source
COPY backend/ ./

# Copy built frontend into backend static dir
COPY --from=frontend-builder /app/frontend/dist ../frontend/dist

# Pre-download a common model so first request isn't slow
# (optional — comment out to save build time, models download on first use)
RUN python -c "from models.translator import load_model, get_model_name; load_model(get_model_name('en','es'))" || true

EXPOSE 8000
ENV PORT=8000
ENV ENV=production

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
