"""Kokoro: small open-source voice model that runs on a normal CPU."""
import soundfile as sf
from engine.providers import Provider, provider
from engine.speech import speakable
from engine import models

VOICES = ["af_heart", "af_bella", "af_nicole", "af_sarah", "af_nova", "af_sky", "am_michael", "am_adam", "am_eric", "am_liam", "am_onyx", "am_puck",
          "bf_emma", "bf_isabella", "bf_alice", "bm_george", "bm_daniel", "bm_lewis", "bm_fable"]


@provider("voice", "kokoro", "Kokoro (open source, free)", "Runs on GitHub's free computers. 19 English voices.",
          {"voice": {"type": "select", "label": "Voice", "choices": VOICES, "default": "af_heart"},
           "speed": {"type": "number", "label": "Speed", "default": 1.05, "min": 0.8, "max": 1.3, "step": 0.05}})
class Kokoro(Provider):
    def speak(self, lines, folder):
        """Writes vo_<i>.wav per line; returns durations in seconds."""
        from kokoro_onnx import Kokoro as K
        k = K(models.path("kokoro-v1.0.int8.onnx"), models.path("voices-v1.0.bin"))
        lang = "en-gb" if self.cfg["voice"][0] == "b" else "en-us"
        durs = []
        for i, text in enumerate(lines):
            a, sr = k.create(speakable(text), voice=self.cfg["voice"], speed=float(self.cfg["speed"]), lang=lang)
            sf.write(f"{folder}/vo_{i}.wav", a, sr); durs.append(len(a) / sr)
        return durs
