import os
import tempfile
import gradio as gr
import torchaudio
from chatterbox_vc import VoiceConverter

TITLE = "VoiceMorph · Voice Conversion"

def load_model():
    return VoiceConverter.from_pretrained(device="cuda")

vc = load_model()

def convert_voice(source_audio, target_voice):
    if source_audio is None:
        raise gr.Error("Record or upload a source audio clip.")
    if target_voice is None:
        raise gr.Error("Add a target voice reference recording.")
    try:
        output = vc.generate(
            audio=source_audio,
            target_voice_path=target_voice,
        )
        output_path = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
        torchaudio.save(output_path, output.cpu(), 24000)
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
    gr.Markdown("**Note:** This is clip-based conversion, not live/zero-latency voice changing. Keep the Colab session running while using this page.")

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", share=True)
