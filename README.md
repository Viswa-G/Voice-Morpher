# VoiceMorph · Kokoro TTS

VoiceMorph is a browser-based text-to-speech studio powered by the open-weight Kokoro-82M model through the ONNX Runtime. No commercial TTS API key is required.

## Current deployment layout

- GitHub Pages: static frontend in `index.html`.
- Railway: on-demand FastAPI backend, deployed from this repository's `Dockerfile`.
- Kokoro: quantized INT8 ONNX model downloaded during the Railway image build.

## Deploy the backend to Railway

1. Sign in at https://railway.com/ and create a new project.
2. Choose **Deploy from GitHub repo** and select `Viswa-G/Voice-Morpher`.
3. Railway detects the root `Dockerfile` and builds the API.
4. In the service's **Settings → Networking**, generate a public domain.
5. In **Variables**, add:
   - `CORS_ORIGINS=https://viswa-g.github.io,http://localhost:3000`
   - Optionally `MAX_CHARS=1200` and `RATE_LIMIT_PER_MINUTE=8`.
6. In the service's **Settings → Deploy**, enable the Free plan's sleep/serverless behaviour if it is not already enabled.
7. Open the public domain plus `/health`. It should return JSON with `ok: true`.
8. Open the VoiceMorph website, paste the Railway domain into the **TTS backend URL** field, and save it.

## Free-tier reality check

Railway's Free plan currently includes $5 of monthly usage and up to 0.5 GB RAM per service. The model uses the quantized INT8 ONNX file to reduce memory, and ONNX Runtime threads are limited to reduce overhead. However, the actual peak RAM must be tested on the deployed service. If it exceeds the Free plan's memory ceiling, the backend will restart or fail; do not upgrade or add billing without checking with the project owner.

Free services sleep after a period of inactivity and wake on the next request. The first request after sleeping may take longer. Once the monthly usage credit is exhausted, the service stops until the next cycle.

## Voice and accent limitations

The standard Kokoro English voice set has native US and UK English voices. Indian English and Australian English are included as clearly labelled nearest-voice fallbacks, not native accent models. The selected voice cannot guarantee those regional accents.

The delivery selector changes speaking rate subtly. Automatic delivery is a lightweight text heuristic, not a dedicated emotion model. Kokoro does not provide ElevenLabs-style emotion tags in this integration. The feminine voice options are not genuine child voices.

## API

- `GET /health` — health check.
- `GET /api/voices` — available voice profiles.
- `POST /api/tts` — JSON body: `{"text":"Hello!","accent":"american","speed":1.0,"delivery":"auto"}`. Returns MP3 audio.

## Local development

```bash
pip install -r requirements.txt
# Download kokoro-v1.0.int8.onnx and voices-v1.0.bin into ./models
KOKORO_MODEL_PATH=./models/kokoro-v1.0.int8.onnx KOKORO_VOICES_PATH=./models/voices-v1.0.bin uvicorn server:app --reload
```

Model weights: Kokoro-82M, Apache-2.0. Runtime wrapper: kokoro-onnx. See https://github.com/thewh1teagle/kokoro-onnx.
