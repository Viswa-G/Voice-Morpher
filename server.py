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
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["Content-Disposition"],
    max_age=600,
)

engine = None
engine_lock = threading.Lock()
request_log = defaultdict(deque)
preview_cache = {}

# English voices bundled with the installed Kokoro voice pack.
# The current kokoro-v1.0.int8.onnx checkpoint supports English (US/UK).
VOICE_CATALOG = [
    {"id":"af_heart","name":"Heart","accent":"American","gender":"Female","lang":"en-us"},
    {"id":"af_alloy","name":"Alloy","accent":"American","gender":"Female","lang":"en-us"},
    {"id":"af_aoede","name":"Aoede","accent":"American","gender":"Female","lang":"en-us"},
    {"id":"af_bella","name":"Bella","accent":"American","gender":"Female","lang":"en-us"},
    {"id":"af_jessica","name":"Jessica","accent":"American","gender":"Female","lang":"en-us"},
    {"id":"af_kore","name":"Kore","accent":"American","gender":"Female","lang":"en-us"},
    {"id":"af_nicole","name":"Nicole","accent":"American","gender":"Female","lang":"en-us"},
    {"id":"af_nova","name":"Nova","accent":"American","gender":"Female","lang":"en-us"},
    {"id":"af_river","name":"River","accent":"American","gender":"Female","lang":"en-us"},
    {"id":"af_sarah","name":"Sarah","accent":"American","gender":"Female","lang":"en-us"},
    {"id":"af_sky","name":"Sky","accent":"American","gender":"Female","lang":"en-us"},
    {"id":"am_adam","name":"Adam","accent":"American","gender":"Male","lang":"en-us"},
    {"id":"am_echo","name":"Echo","accent":"American","gender":"Male","lang":"en-us"},
    {"id":"am_eric","name":"Eric","accent":"American","gender":"Male","lang":"en-us"},
    {"id":"am_fenrir","name":"Fenrir","accent":"American","gender":"Male","lang":"en-us"},
    {"id":"am_liam","name":"Liam","accent":"American","gender":"Male","lang":"en-us"},
    {"id":"am_michael","name":"Michael","accent":"American","gender":"Male","lang":"en-us"},
    {"id":"am_onyx","name":"Onyx","accent":"American","gender":"Male","lang":"en-us"},
    {"id":"am_puck","name":"Puck","accent":"American","gender":"Male","lang":"en-us"},
    {"id":"am_santa","name":"Santa","accent":"American","gender":"Male","lang":"en-us"},
    {"id":"bf_alice","name":"Alice","accent":"British","gender":"Female","lang":"en-gb"},
    {"id":"bf_emma","name":"Emma","accent":"British","gender":"Female","lang":"en-gb"},
    {"id":"bf_isabella","name":"Isabella","accent":"British","gender":"Female","lang":"en-gb"},
    {"id":"bf_lily","name":"Lily","accent":"British","gender":"Female","lang":"en-gb"},
    {"id":"bm_daniel","name":"Daniel","accent":"British","gender":"Male","lang":"en-gb"},
    {"id":"bm_fable","name":"Fable","accent":"British","gender":"Male","lang":"en-gb"},
    {"id":"bm_george","name":"George","accent":"British","gender":"Male","lang":"en-gb"},
    {"id":"bm_lewis","name":"Lewis","accent":"British","gender":"Male","lang":"en-gb"},
]
VOICE_BY_ID = {voice["id"]: voice for voice in VOICE_CATALOG}

class SpeechRequest(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_CHARS)
    voice_id: str = Field(default="af_heart")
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
    return {"voices": VOICE_CATALOG, "count": len(VOICE_CATALOG)}

@app.get("/api/preview/{voice_id}")
def voice_preview(voice_id: str):
    voice = voice_id.strip().lower()
    voice_info = VOICE_BY_ID.get(voice)
    if not voice_info:
        raise HTTPException(status_code=404, detail="Unsupported Kokoro voice.")
    # Generate each fixed sample only once per running backend instance.
    with engine_lock:
        audio = preview_cache.get(voice)
        if audio is None:
            try:
                tts = get_engine()
                samples, sample_rate = tts.create(
                    "Hello, welcome to VoiceMorph!",
                    voice=voice,
                    speed=1.0,
                    lang=voice_info["lang"],
                )
                samples = np.asarray(samples, dtype=np.float32)
                with tempfile.TemporaryDirectory() as tmp:
                    wav_path = Path(tmp) / "preview.wav"
                    mp3_path = Path(tmp) / "preview.mp3"
                    sf.write(str(wav_path), samples, sample_rate, subtype="PCM_16")
                    subprocess.run(
                        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(wav_path),
                         "-codec:a", "libmp3lame", "-q:a", "3", str(mp3_path)],
                        check=True, timeout=30, capture_output=True
                    )
                    audio = mp3_path.read_bytes()
                preview_cache[voice] = audio
            except Exception as exc:
                raise HTTPException(status_code=500, detail=f"Preview generation failed: {str(exc)[:200]}") from exc
    return Response(
        content=audio,
        media_type="audio/mpeg",
        headers={"Cache-Control": "public, max-age=86400"}
    )


@app.post("/api/tts")
def text_to_speech(payload: SpeechRequest, request: Request):
    check_rate_limit(request)
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="Enter some text first.")
    voice = payload.voice_id.strip().lower()
    voice_info = VOICE_BY_ID.get(voice)
    if not voice_info:
        raise HTTPException(status_code=400, detail="Unsupported Kokoro voice.")
    lang = voice_info["lang"]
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
