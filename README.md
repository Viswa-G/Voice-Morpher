# VoiceMorph

A browser-based voice conversion studio with a static GitHub Pages frontend and a Chatterbox Voice Conversion backend hosted in Google Colab.

## Run the website

1. Open this repository's **Settings → Pages**.
2. Under **Build and deployment**, choose **Deploy from a branch**.
3. Select branch **main** and folder **/(root)**, then Save.
4. Wait for GitHub Pages to publish: https://viswa-g.github.io/Voice-Morpher/

## Run the voice conversion backend

1. Open [VoiceMorph_Colab.ipynb](https://colab.research.google.com/github/Viswa-G/Voice-Morpher/blob/main/VoiceMorph_Colab.ipynb) in Google Colab.
2. In Colab, choose **Runtime → Change runtime type → T4 GPU** if available.
3. Run the first cell to clone the repository and install dependencies.
4. Run the second cell. Wait for the Gradio public URL ending in `.gradio.live`.
5. Open the website and paste that URL into the connection field.

Keep the Colab session running while using the studio. If the session expires, restart the notebook and connect the new URL.

## Components

- `index.html` - responsive website and embedded Gradio studio.
- `VoiceMorph_Colab.ipynb` - Colab setup for Chatterbox voice conversion.
- `app.py` - Gradio conversion interface.
- `requirements.txt` - Python dependencies.

## Limitations and responsible use

This is clip-based conversion, not real-time, zero-latency voice changing. GPU access and session duration depend on Colab availability. The first run downloads model weights and may take a while. Use only voice samples you own or have permission to use. Do not use voice conversion to impersonate someone or mislead others.
