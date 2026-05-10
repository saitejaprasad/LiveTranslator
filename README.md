# 🌐 LinguaFlow ML — Local Neural Translation

**Real-time voice & text translation using local ML models. Zero API keys. Runs 100% on your machine.**

---

## 🧠 ML Architecture

### Production: Helsinki-NLP MarianMT
```
Input Text
    ↓
SentencePiece Tokenizer (BPE)
    ↓
Transformer Encoder (6 layers, 512-dim, 8 heads)
  ├── Multi-Head Self-Attention
  ├── Feed-Forward Network
  └── Layer Normalization
    ↓
Transformer Decoder (6 layers)
  ├── Masked Self-Attention (causal)
  ├── Cross-Attention over encoder output  ← This is where translation happens
  ├── Feed-Forward Network
  └── Layer Normalization
    ↓
Beam Search (k=4) → Output tokens
    ↓
SentencePiece Detokenizer
    ↓
Translated Text
```

Models trained on **OPUS corpus** (millions of sentence pairs from books, subtitles, Wikipedia).  
No API key — models download from Hugging Face Hub on first use and are cached locally.

### Educational: Seq2Seq from Scratch (`backend/models/ml_scratch.py`)
Full implementation of:
- Positional Encoding (sine/cosine)
- Multi-Head Attention (`Q·K^T / √d_k`)
- Encoder/Decoder Transformer blocks
- Label Smoothing Loss
- Beam Search & Greedy Decoding
- Transformer LR scheduler (warmup)

---

## 📁 Project Structure

```
linguaflow-ml/
├── backend/
│   ├── main.py                    # FastAPI app + CORS + static serving
│   ├── requirements.txt           # PyTorch, Transformers, FastAPI…
│   ├── models/
│   │   ├── translator.py          # MarianMT model manager + inference
│   │   └── ml_scratch.py         # Seq2Seq Transformer built from scratch
│   └── routers/
│       └── translate.py           # /api/translate, /api/translate/stream
├── frontend/
│   ├── src/
│   │   ├── App.jsx                # Full UI
│   │   ├── hooks/
│   │   │   ├── useTranslation.js  # SSE streaming client
│   │   │   ├── useVoiceInput.js   # Web Speech API mic
│   │   │   └── useTTS.js          # Text-to-speech output
│   │   └── utils/languages.js    # 29 languages + BCP47 codes
│   └── vite.config.js
├── Dockerfile                     # Multi-stage: Node build + Python serve
├── docker-compose.yml
├── render.yaml                    # Render.com deploy config
└── linguaflow-ml.code-workspace  # VS Code workspace
```

---

## 🚀 Local Setup

### Prerequisites
- Python 3.11+
- Node.js 18+
- ~2GB disk for model cache (downloaded on first use)

### Step 1 — Clone & open in VS Code
```bash
code linguaflow-ml.code-workspace
```

### Step 2 — Install backend
```bash
cd backend
pip install -r requirements.txt
```

Or create a virtual environment (recommended):
```bash
cd backend
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Step 3 — Install frontend
```bash
cd frontend
npm install
```

### Step 4 — Run
```bash
# From root (runs both together)
npm install          # installs concurrently
npm run dev
```

Or separately:
```bash
# Terminal 1 — ML backend
cd backend && uvicorn main:app --reload --port 8000

# Terminal 2 — React frontend
cd frontend && npm run dev
```

Open → **http://localhost:5173**

> On first translation, the model downloads (~300MB). Subsequent runs use the cache.

---

## 🎤 Voice Features

| Feature | How it works |
|---|---|
| Voice Input | Web Speech API (SpeechRecognition) |
| Live interim | Shown in italic while you speak |
| Auto-translate | Fires 200ms after each final phrase |
| Output: Text | Default — shows translated text |
| Output: Voice | SpeechSynthesis reads the translation |
| Auto-speak | Reads every translation automatically |

**Best browser**: Chrome or Edge (Web Speech API has best support)

---

## 🧪 Run the ML Demo (from scratch)
```bash
npm run train:demo
# or
cd backend && python models/ml_scratch.py --demo
```
Trains a tiny Transformer on English↔Spanish number words and shows beam search decoding.

---

## 🌍 Deploy

### Option A — Docker (anywhere)
```bash
docker build -t linguaflow-ml .
docker run -p 8000:8000 linguaflow-ml
```

### Option B — Docker Compose
```bash
docker-compose up --build
```

### Option C — Render.com
1. Push to GitHub
2. New Web Service → connect repo
3. Render auto-reads `render.yaml` (Docker deploy)
4. Add a **5GB disk** at `/root/.cache/huggingface` (for model persistence)
5. Deploy → your app is live with HTTPS

### Option D — Railway
```bash
npm install -g @railway/cli
railway login && railway init && railway up
```

---

## 🔧 API Endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/api/health` | Server status + loaded models count |
| GET | `/api/languages` | Supported languages list |
| GET | `/api/models` | Currently loaded model names |
| POST | `/api/translate` | Translate (JSON response) |
| POST | `/api/translate/stream` | Translate (SSE streaming) |
| POST | `/api/detect` | Detect language of text |

### Example
```bash
curl -X POST http://localhost:8000/api/translate \
  -H "Content-Type: application/json" \
  -d '{"text": "Hello world", "fromLang": "English", "toLang": "Spanish"}'
# → {"translation": "Hola mundo", "detectedLang": null}
```

---

## 📦 Supported Languages (29)

English, Spanish, French, German, Italian, Portuguese, Russian, Japanese, Chinese (Simplified), Korean, Arabic, Hindi, Telugu, Tamil, Bengali, Dutch, Polish, Turkish, Swedish, Greek, Hebrew, Ukrainian, Vietnamese, Indonesian, Finnish, Czech, Romanian, Danish, Norwegian

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| ML Models | Helsinki-NLP MarianMT (OPUS-trained) |
| ML Framework | PyTorch + HuggingFace Transformers |
| Tokenizer | SentencePiece (BPE) |
| Backend | FastAPI + uvicorn |
| Streaming | Server-Sent Events (SSE) |
| Lang detect | langdetect (character n-gram) |
| Frontend | React 18 + Vite |
| Voice Input | Web Speech API (SpeechRecognition) |
| Voice Output | Web Speech API (SpeechSynthesis) |
| Deploy | Docker / Render / Railway |
