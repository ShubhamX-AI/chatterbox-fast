#import torchaudio as ta
import soundfile as sf
import torch
from src.chatterbox.tts import ChatterboxTTS

# Automatically detect the best available device
if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

print(f"Using device: {device}")

model = ChatterboxTTS.from_pretrained(device=device)

text = "Ezreal and Jinx teamed up with Ahri, Yasuo, and Teemo to take down the enemy's Nexus in an epic late-game pentakill."
sf.write("output.wav", next(model.generate_stream(text)).squeeze().cpu().numpy(), 24000)
#wav = model.generate(text)
#sf.write("test-1.wav", wav, 24000)

# If you want to synthesize with a different voice, specify the audio prompt
#AUDIO_PROMPT_PATH = "YOUR_FILE.wav"
#wav = model.generate(text, audio_prompt_path=AUDIO_PROMPT_PATH)
#ta.save("test-2.wav", wav, model.sr)