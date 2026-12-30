import io
import os
import re
import subprocess
import tempfile
import threading
import time
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel, Field
from kokoro_onnx import Kokoro

MODEL_PATH = Path(os.getenv("KOKORO_MODEL_PATH", "/app/models/kokoro-v1.0.int8.onnx"))
VOICES_PATH = Path(os.getenv("KOKORO_VOICES_PATH", "/app/models/voices-v1.0.bin"))
MAX_CHARS = int(os.getenv("MAX_CHARS", "1200"))
RATE_LIMIT = int(os.getenv("RATE_LIMIT_PER_MINUTE", "8"))

app = FastAPI(title="VoiceMorph Kokoro API", version="1.0.0")
# Allow the exact production Vercel origin explicitly.
# Keep wildcard access for direct API clients; this API does not use cookies.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://voicemorph-viswaganesanofficial-4992.vercel.app",
        "https://viswa-g.github.io",
        "http://localhost:3000",
        "http://127.0.0.1:5500",
    ],
    allow_origin_regex=r"https://.*\\.vercel\\.app",
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["Content-Disposition"],
    max_age=600,
)

engine = None
engine_lock = threading.Lock()
request_log = defaultdict(deque)

VOICE_MAP = {
    "american": ("af_heart", "en-us"),
    "british": ("bf_emma", "en-gb"),
    # Kokoro's standard English checkpoint does not include native Indian-English
    # or Australian-English voices. These are transparent nearest-voice fallbacks.
    "indian": ("af_heart", "en-us"),
    "australian": ("bf_emma", "en-gb"),
}

class SpeechRequest(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_CHARS)
    accent: str = Field(default="american")
    speed: float = Field(default=1.0, ge=0.8, le=1.2)
    delivery: str = Field(default="auto")

def get_engine():
    global engine
    if engine is None:
        if not MODEL_PATH.exists() or not VOICES_PATH.exists():
            raise RuntimeError("Kokoro model files are missing.")
        engine = Kokoro(str(MODEL_PATH), str(VOICES_PATH))
    return engine

def detect_delivery(text: str) -> str:
    t = text.lower()
    if "?" in text or re.search(r"\b(why|how|what|really|wonder)\b", t):
        return "curious"
    if "!" in text or re.search(r"\b(amazing|yay|excited|love|wonderful|happy)\b", t):
        return "cheerful"
    if re.search(r"\b(sorry|sad|miss|gentle|please|quietly)\b", t):
        return "gentle"
    return "natural"

def apply_delivery_speed(base: float, delivery: str, text: str) -> float:
    mood = detect_delivery(text) if delivery == "auto" else delivery
    factors = {"cheerful": 1.06, "curious": 0.98, "gentle": 0.92, "dramatic": 0.90, "natural": 1.0}
    return max(0.8, min(1.2, base * factors.get(mood, 1.0)))

def check_rate_limit(request: Request):
    ip = request.client.host if request.client else "unknown"
    now = time.time()
    q = request_log[ip]
    while q and now - q[0] > 60:
        q.popleft()
    if len(q) >= RATE_LIMIT:
        raise HTTPException(status_code=429, detail="Rate limit reached. Please wait a minute.")
    q.append(now)

@app.get("/health")
def health():
    return {"ok": True, "engine": "kokoro-onnx", "model_ready": MODEL_PATH.exists() and VOICES_PATH.exists()}

@app.get("/api/voices")
def voices():
    return {
        "voices": [
            {"id": "american", "name": "American", "voice": "af_heart", "native": True},
            {"id": "british", "name": "British", "voice": "bf_emma", "native": True},
            {"id": "indian", "name": "Indian English", "voice": "af_heart", "native": False, "note": "Closest available fallback: American English"},
            {"id": "australian", "name": "Australian", "voice": "bf_emma", "native": False, "note": "Closest available fallback: British English"},
        ]
    }

@app.post("/api/tts")
def text_to_speech(payload: SpeechRequest, request: Request):
    check_rate_limit(request)
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="Enter some text first.")
    accent = payload.accent.lower()
    if accent not in VOICE_MAP:
        raise HTTPException(status_code=400, detail="Unsupported accent option.")
    voice, lang = VOICE_MAP[accent]
    speed = apply_delivery_speed(payload.speed, payload.delivery, text)
    try:
        with engine_lock:
            tts = get_engine()
            samples, sample_rate = tts.create(text, voice=voice, speed=speed, lang=lang)
        samples = np.asarray(samples, dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "speech.wav"
            mp3_path = Path(tmp) / "speech.mp3"
            sf.write(str(wav_path), samples, sample_rate, subtype="PCM_16")
            subprocess.run(
                ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(wav_path),
                 "-codec:a", "libmp3lame", "-q:a", "3", str(mp3_path)],
                check=True, timeout=30, capture_output=True
            )
            audio = mp3_path.read_bytes()
        return Response(
            content=audio,
            media_type="audio/mpeg",
            headers={"Content-Disposition": 'attachment; filename="voicemorph.mp3"', "Cache-Control": "no-store"}
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Speech generation failed: {str(exc)[:240]}") from exc
