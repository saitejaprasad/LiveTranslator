"""
LinguaFlow ML Backend
=====================
FastAPI server powering real neural machine translation
using Helsinki-NLP MarianMT models (no API key needed).

Start:
  uvicorn main:app --reload --host 0.0.0.0 --port 8000
"""

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from routers.translate import router as translate_router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


# ── Lifespan: pre-warm a common model on startup ─────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("🚀 LinguaFlow ML starting up...")
    # Pre-load English↔Spanish to warm up the model pipeline
    try:
        from models.translator import load_model, get_model_name
        name = get_model_name("en", "es")
        load_model(name)
        logger.info("✅ Warm-up model loaded")
    except Exception as e:
        logger.warning(f"⚠ Warm-up skipped: {e}")
    yield
    logger.info("👋 LinguaFlow ML shutting down")


app = FastAPI(
    title="LinguaFlow ML",
    description="Real-time neural translation — no API key required",
    version="1.0.0",
    lifespan=lifespan,
)

# ── CORS ──────────────────────────────────────────────────────────────────────
origins = os.getenv("CORS_ORIGINS", "http://localhost:5173,http://localhost:3000").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Routers ───────────────────────────────────────────────────────────────────
app.include_router(translate_router)

# ── Serve built frontend in production ───────────────────────────────────────
dist = Path(__file__).parent.parent / "frontend" / "dist"
if dist.exists():
    app.mount("/", StaticFiles(directory=str(dist), html=True), name="static")
    logger.info(f"Serving frontend from {dist}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", 8000)),
        reload=os.getenv("ENV", "development") == "development",
        workers=1,  # Keep 1 worker — model cache is in-process
    )
