"""
Translation API Router
======================
Provides:
  POST /api/translate        — standard JSON response
  POST /api/translate/stream — Server-Sent Events streaming
  POST /api/detect           — language detection
  GET  /api/models           — loaded model list
  GET  /api/languages        — supported languages
"""

import asyncio
import json
import logging
from typing import Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from models.translator import (
    translate_text,
    detect_language,
    get_loaded_models,
    LANG_CODE_MAP,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api")


# ── Schemas ───────────────────────────────────────────────────────────────────
class TranslateRequest(BaseModel):
    text: str
    fromLang: str = "auto"
    toLang: str


class DetectRequest(BaseModel):
    text: str


# ── Helpers ───────────────────────────────────────────────────────────────────
def resolve_src_lang(from_lang: str, text: str) -> str:
    if from_lang == "auto" or not from_lang:
        return detect_language(text)
    return from_lang


def chunk_text(text: str, chunk_size: int = 8) -> list[str]:
    """
    Split translation output into word chunks for streaming simulation.
    MarianMT generates the full output at once, so we chunk it for UX.
    """
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i:i + chunk_size])
        # Add space before (except first)
        chunks.append(("" if i == 0 else " ") + chunk)
    return chunks


# ── Routes ────────────────────────────────────────────────────────────────────
@router.get("/health")
async def health():
    return {"status": "ok", "models_loaded": len(get_loaded_models())}


@router.get("/languages")
async def get_languages():
    langs = list(LANG_CODE_MAP.keys())
    return {
        "source": ["Auto Detect"] + langs,
        "target": langs,
    }


@router.get("/models")
async def list_models():
    return {"loaded": get_loaded_models()}


@router.post("/detect")
async def detect_lang(req: DetectRequest):
    if not req.text.strip():
        raise HTTPException(400, "Text is required")
    lang = detect_language(req.text)
    return {"language": lang}


@router.post("/translate")
async def translate(req: TranslateRequest):
    if not req.text.strip():
        raise HTTPException(400, "Text is required")
    if not req.toLang:
        raise HTTPException(400, "toLang is required")

    src = resolve_src_lang(req.fromLang, req.text)

    try:
        result = await asyncio.get_event_loop().run_in_executor(
            None,
            translate_text,
            req.text,
            src,
            req.toLang,
        )
        return {
            "translation": result,
            "detectedLang": src if req.fromLang == "auto" else None,
        }
    except Exception as e:
        logger.error(f"Translation error: {e}")
        raise HTTPException(500, f"Translation failed: {str(e)}")


@router.post("/translate/stream")
async def translate_stream(req: TranslateRequest, request: Request):
    """
    Streaming translation via Server-Sent Events.
    Runs translation in a thread pool (MarianMT is synchronous),
    then streams tokens back chunk by chunk.
    """
    if not req.text.strip():
        raise HTTPException(400, "Text is required")

    src = resolve_src_lang(req.fromLang, req.text)

    async def event_generator():
        try:
            # Run blocking ML inference in thread pool
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(
                None,
                translate_text,
                req.text,
                src,
                req.toLang,
            )

            # Send detected language first
            if req.fromLang == "auto":
                yield {
                    "event": "detected",
                    "data": json.dumps({"lang": src}),
                }

            # Stream result in chunks (simulate token-by-token)
            chunks = chunk_text(result, chunk_size=5)
            for i, chunk in enumerate(chunks):
                if await request.is_disconnected():
                    break
                yield {
                    "event": "token",
                    "data": json.dumps({"token": chunk}),
                }
                # Small delay between chunks for streaming feel
                await asyncio.sleep(0.04)

            yield {"event": "done", "data": json.dumps({"status": "complete"})}

        except Exception as e:
            logger.error(f"Stream error: {e}")
            yield {
                "event": "error",
                "data": json.dumps({"error": str(e)}),
            }

    return EventSourceResponse(event_generator())
