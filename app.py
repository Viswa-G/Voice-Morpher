import os
import tempfile
import gradio as gr
import soundfile as sf
import numpy as np
import torch
from chatterbox_vc import VoiceConverter

TITLE = "VoiceMorph · Voice Conversion"
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
converter = VoiceConverter(device=DEVICE)

def convert_voice(source_audio, target_voice):
    if not source_audio:
        raise gr.Error("Record or upload a source audio clip.")
    if not target_voice:
        raise gr.Error("Add a target voice reference recording.")
    try:
        output_path = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
        waveform = converter.convert(source_audio, target_voice, output_path)
        if not os.path.exists(output_path) or os.path.getsize(output_path) == 0:
            sf.write(output_path, np.asarray(waveform, dtype=np.float32), converter.sample_rate)
        return output_path
    except Exception as exc:
        raise gr.Error(f"Conversion failed: {exc}")

with gr.Blocks(title=TITLE, theme=gr.themes.Soft()) as demo:
    gr.Markdown("# VoiceMorph\n### Change the voice. Keep the words.\nUpload a source clip and a target voice reference. Only use voices you have permission to use.")
    with gr.Row():
        with gr.Column():
            source = gr.Audio(label="Source audio · what you want to say", sources=["upload", "microphone"], type="filepath")
            target = gr.Audio(label="Target voice · voice identity reference", sources=["upload", "microphone"], type="filepath")
            run = gr.Button("Convert voice", variant="primary")
        with gr.Column():
            result = gr.Audio(label="Converted audio", type="filepath")
    run.click(convert_voice, inputs=[source, target], outputs=result)
    gr.Markdown(f"**Runtime:** {DEVICE}. This is clip-based conversion, not live/zero-latency voice changing. Keep the Colab session running while using this page.")

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", share=True)
