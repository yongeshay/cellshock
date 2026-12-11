"""Piper: fast open-source voices that run on a normal CPU. Voices download from Hugging Face (rhasspy/piper-voices)."""
import os, urllib.request, wave
from engine.providers import Provider, provider
from engine.speech import speakable
from engine import models

VOICES = {"en_US-lessac-high": "en/en_US/lessac/high", "en_US-ryan-high": "en/en_US/ryan/high", "en_US-amy-medium": "en/en_US/amy/medium",
          "en_US-libritts_r-medium": "en/en_US/libritts_r/medium", "en_GB-alba-medium": "en/en_GB/alba/medium", "en_GB-northern_english_male-medium": "en/en_GB/northern_english_male/medium"}
HF = "https://huggingface.co/rhasspy/piper-voices/resolve/main"


@provider("voice", "piper", "Piper (open source, free)", "Very fast CPU voices. Clear, slightly flatter than Kokoro.",
          {"voice": {"type": "select", "label": "Voice", "choices": list(VOICES), "default": "en_US-lessac-high"},
           "speed": {"type": "number", "label": "Speed", "default": 1.0, "min": 0.8, "max": 1.3, "step": 0.05}})
class Piper(Provider):
    def _model(self):
        name = self.cfg["voice"]; d = os.path.join(models.CACHE, "piper"); os.makedirs(d, exist_ok=True)
        for ext in (".onnx", ".onnx.json"):
            p = os.path.join(d, name + ext)
            if not os.path.exists(p): urllib.request.urlretrieve(f"{HF}/{VOICES[name]}/{name}{ext}", p)
        return os.path.join(d, name + ".onnx")

    def speak(self, lines, folder):
        from piper import PiperVoice
        v = PiperVoice.load(self._model()); durs = []
        try:
            from piper import SynthesisConfig
            cfg = SynthesisConfig(length_scale=1 / float(self.cfg["speed"]))
        except ImportError:
            cfg = None
        for i, text in enumerate(lines):
            path = f"{folder}/vo_{i}.wav"
            with wave.open(path, "wb") as w:
                if hasattr(v, "synthesize_wav"): v.synthesize_wav(speakable(text), w, syn_config=cfg) if cfg else v.synthesize_wav(speakable(text), w)
                else: v.synthesize(speakable(text), w, length_scale=1 / float(self.cfg["speed"]))
            with wave.open(path) as w: durs.append(w.getnframes() / w.getframerate())
        return durs
