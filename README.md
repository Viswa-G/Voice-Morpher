# VoiceMorph

A browser-based voice conversion studio with a static GitHub Pages frontend and a Chatterbox Voice Conversion backend hosted in Google Colab.

## Setup

1. Open `VoiceMorph_Colab.ipynb` in Google Colab.
2. Run the notebook cells and wait for the Gradio public URL ending in `.gradio.live`.
3. Open the GitHub Pages website and paste that URL into the connection field.
4. Keep the Colab session running while using the studio.

## Components

- `index.html` - responsive website and embedded Gradio studio.
- `VoiceMorph_Colab.ipynb` - Colab setup for Chatterbox voice conversion.
- `app.py` - Gradio conversion interface.
- `requirements.txt` - Python dependencies.

## Limitations

This is clip-based voice conversion, not real-time, zero-latency voice changing. GPU access and session duration depend on Colab availability. Use only voice samples you own or have permission to use.
