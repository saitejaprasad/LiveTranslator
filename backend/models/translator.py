"""
ML Model Manager
=================
Uses Helsinki-NLP MarianMT models from Hugging Face.
Models are downloaded once and cached in ~/.cache/huggingface/
No API key needed — pure local neural machine translation.

Architecture: Encoder-Decoder Transformer (Marian NMT)
  - Tokenizer: SentencePiece
  - Attention: Multi-head self + cross attention
  - Training data: OPUS corpus (millions of sentence pairs)
"""

import logging
from functools import lru_cache
from typing import Optional
from transformers import MarianMTModel, MarianTokenizer
import torch

logger = logging.getLogger(__name__)

# ── Language code map ─────────────────────────────────────────────────────────
# Maps our UI language names → Helsinki-NLP ISO codes
LANG_CODE_MAP = {
    "English":               "en",
    "Spanish":               "es",
    "French":                "fr",
    "German":                "de",
    "Italian":               "it",
    "Portuguese":            "pt",
    "Russian":               "ru",
    "Japanese":              "jap",
    "Chinese (Simplified)":  "zh",
    "Chinese (Traditional)": "zh",
    "Korean":                "ko",
    "Arabic":                "ar",
    "Hindi":                 "hi",
    "Telugu":                "te",
    "Tamil":                 "ta",
    "Bengali":               "bn",
    "Dutch":                 "nl",
    "Polish":                "pl",
    "Turkish":               "tr",
    "Swedish":               "sv",
    "Greek":                 "el",
    "Hebrew":                "he",
    "Ukrainian":             "uk",
    "Vietnamese":            "vi",
    "Indonesian":            "id",
    "Finnish":               "fi",
    "Norwegian":             "no",
    "Danish":                "da",
    "Czech":                 "cs",
    "Romanian":              "ro",
}

# Helsinki-NLP model naming: Helsinki-NLP/opus-mt-{src}-{tgt}
# Some language pairs use special OPUS-100 or OPUS-MT-TC-LARGE models
SPECIAL_MODELS = {
    # (src_code, tgt_code) -> model_name
    ("zh", "en"): "Helsinki-NLP/opus-mt-zh-en",
    ("en", "zh"): "Helsinki-NLP/opus-mt-en-zh",
    ("ja", "en"): "Helsinki-NLP/opus-mt-ja-en",
    ("en", "ja"): "Helsinki-NLP/opus-mt-en-jap",
    ("ar", "en"): "Helsinki-NLP/opus-mt-ar-en",
    ("en", "ar"): "Helsinki-NLP/opus-mt-en-ar",
    ("hi", "en"): "Helsinki-NLP/opus-mt-hi-en",
    ("en", "hi"): "Helsinki-NLP/opus-mt-en-hi",
    ("ru", "en"): "Helsinki-NLP/opus-mt-ru-en",
    ("en", "ru"): "Helsinki-NLP/opus-mt-en-ru",
    ("ko", "en"): "Helsinki-NLP/opus-mt-ko-en",
    ("en", "ko"): "Helsinki-NLP/opus-mt-en-ko",
    ("tr", "en"): "Helsinki-NLP/opus-mt-tr-en",
    ("en", "tr"): "Helsinki-NLP/opus-mt-en-tr",
    ("he", "en"): "Helsinki-NLP/opus-mt-he-en",
    ("en", "he"): "Helsinki-NLP/opus-mt-en-he",
    ("uk", "en"): "Helsinki-NLP/opus-mt-uk-en",
    ("en", "uk"): "Helsinki-NLP/opus-mt-en-uk",
    ("vi", "en"): "Helsinki-NLP/opus-mt-vi-en",
    ("en", "vi"): "Helsinki-NLP/opus-mt-en-vi",
    ("id", "en"): "Helsinki-NLP/opus-mt-id-en",
    ("en", "id"): "Helsinki-NLP/opus-mt-en-id",
    ("te", "en"): "Helsinki-NLP/opus-mt-dra-en",   # Dravidian group
    ("en", "te"): "Helsinki-NLP/opus-mt-en-dra",
    ("ta", "en"): "Helsinki-NLP/opus-mt-dra-en",
    ("en", "ta"): "Helsinki-NLP/opus-mt-en-dra",
    ("bn", "en"): "Helsinki-NLP/opus-mt-bn-en",
    ("en", "bn"): "Helsinki-NLP/opus-mt-en-bn",
    ("nl", "en"): "Helsinki-NLP/opus-mt-nl-en",
    ("en", "nl"): "Helsinki-NLP/opus-mt-en-nl",
    ("pl", "en"): "Helsinki-NLP/opus-mt-pl-en",
    ("en", "pl"): "Helsinki-NLP/opus-mt-en-pl",
    ("el", "en"): "Helsinki-NLP/opus-mt-el-en",
    ("en", "el"): "Helsinki-NLP/opus-mt-en-el",
    ("sv", "en"): "Helsinki-NLP/opus-mt-sv-en",
    ("en", "sv"): "Helsinki-NLP/opus-mt-en-sv",
    ("fi", "en"): "Helsinki-NLP/opus-mt-fi-en",
    ("en", "fi"): "Helsinki-NLP/opus-mt-en-fi",
    ("da", "en"): "Helsinki-NLP/opus-mt-da-en",
    ("en", "da"): "Helsinki-NLP/opus-mt-en-da",
    ("cs", "en"): "Helsinki-NLP/opus-mt-cs-en",
    ("en", "cs"): "Helsinki-NLP/opus-mt-en-cs",
    ("ro", "en"): "Helsinki-NLP/opus-mt-ro-en",
    ("en", "ro"): "Helsinki-NLP/opus-mt-en-ro",
    ("no", "en"): "Helsinki-NLP/opus-mt-no-en",
    ("en", "no"): "Helsinki-NLP/opus-mt-en-no",
    ("pt", "en"): "Helsinki-NLP/opus-mt-ROMANCE-en",
    ("es", "en"): "Helsinki-NLP/opus-mt-ROMANCE-en",
    ("fr", "en"): "Helsinki-NLP/opus-mt-ROMANCE-en",
    ("it", "en"): "Helsinki-NLP/opus-mt-ROMANCE-en",
    ("en", "pt"): "Helsinki-NLP/opus-mt-en-ROMANCE",
    ("en", "es"): "Helsinki-NLP/opus-mt-en-ROMANCE",
    ("en", "fr"): "Helsinki-NLP/opus-mt-en-ROMANCE",
    ("en", "it"): "Helsinki-NLP/opus-mt-en-ROMANCE",
    ("de", "en"): "Helsinki-NLP/opus-mt-de-en",
    ("en", "de"): "Helsinki-NLP/opus-mt-en-de",
}

# ROMANCE model needs language tag prepended to input
ROMANCE_TARGETS = {"es": ">>es<<", "fr": ">>fr<<", "pt": ">>pt<<", "it": ">>it<<"}
ROMANCE_SOURCES = {"es", "fr", "pt", "it"}

# ── Model cache ───────────────────────────────────────────────────────────────
_model_cache: dict = {}

def get_model_name(src_code: str, tgt_code: str) -> Optional[str]:
    """Resolve Helsinki-NLP model name for a language pair."""
    key = (src_code, tgt_code)
    if key in SPECIAL_MODELS:
        return SPECIAL_MODELS[key]
    # Generic fallback
    return f"Helsinki-NLP/opus-mt-{src_code}-{tgt_code}"

def load_model(model_name: str):
    """Load and cache a MarianMT model + tokenizer."""
    if model_name in _model_cache:
        return _model_cache[model_name]

    logger.info(f"📦 Loading model: {model_name}")
    try:
        tokenizer = MarianTokenizer.from_pretrained(model_name)
        model = MarianMTModel.from_pretrained(model_name)
        model.eval()
        # Use GPU if available
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = model.to(device)
        _model_cache[model_name] = (tokenizer, model, device)
        logger.info(f"✅ Model loaded on {device}: {model_name}")
        return _model_cache[model_name]
    except Exception as e:
        logger.error(f"❌ Failed to load {model_name}: {e}")
        raise

def translate_text(
    text: str,
    src_lang: str,
    tgt_lang: str,
    num_beams: int = 4,
    max_length: int = 512,
) -> str:
    """
    Translate text using MarianMT.
    
    Algorithm:
      1. Tokenize with SentencePiece BPE
      2. Encode through Transformer encoder (6 layers, 512 hidden, 8 heads)
      3. Beam search decode through decoder
      4. Detokenize output tokens
    """
    src_code = LANG_CODE_MAP.get(src_lang, src_lang.lower()[:2])
    tgt_code = LANG_CODE_MAP.get(tgt_lang, tgt_lang.lower()[:2])

    if src_code == tgt_code:
        return text

    model_name = get_model_name(src_code, tgt_code)
    tokenizer, model, device = load_model(model_name)

    # ROMANCE models need language prefix tag
    prefix = ""
    if "ROMANCE" in model_name and tgt_code in ROMANCE_TARGETS:
        prefix = ROMANCE_TARGETS[tgt_code] + " "

    # Prepare input
    input_text = prefix + text.strip()
    inputs = tokenizer(
        [input_text],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
    ).to(device)

    with torch.no_grad():
        translated_tokens = model.generate(
            **inputs,
            num_beams=num_beams,
            max_length=max_length,
            early_stopping=True,
            no_repeat_ngram_size=3,
            length_penalty=0.6,
        )

    output = tokenizer.decode(translated_tokens[0], skip_special_tokens=True)
    return output


def detect_language(text: str) -> str:
    """
    Fast language detection using character n-gram statistics (langdetect).
    Falls back to 'English' on failure.
    """
    try:
        from langdetect import detect
        code = detect(text)
        # Reverse-map ISO code → our language name
        reverse = {v: k for k, v in LANG_CODE_MAP.items()}
        return reverse.get(code, "English")
    except Exception:
        return "English"


def get_loaded_models() -> list[str]:
    """Return names of currently loaded models."""
    return list(_model_cache.keys())
