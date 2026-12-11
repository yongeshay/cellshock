"""Very faint ambient bed: slow, soft evolving pad with no beat, so the voice carries the video."""
import numpy as np
from engine.providers import Provider, provider

KEYS = {"warm": [130.8, 196.0, 261.6, 329.6], "airy": [146.8, 220.0, 293.7, 370.0], "deep": [110.0, 164.8, 220.0, 277.2]}


@provider("music", "ambient", "Faint ambient bed (original, free)", "Barely-there pad under the voice, like calm documentary shorts.",
          {"tone": {"type": "select", "label": "Tone", "choices": list(KEYS), "default": "warm"},
           "level": {"type": "number", "label": "Volume", "default": 0.07, "min": 0, "max": 0.3, "step": 0.01}})
class Ambient(Provider):
    def make(self, total, sr):
        n = int(total * sr) + sr; t = np.arange(n) / sr; out = np.zeros(n)
        for j, f in enumerate(KEYS[self.cfg["tone"]]):
            lfo = 0.5 + 0.5 * np.sin(2 * np.pi * (0.05 + 0.017 * j) * t + j)
            out += (np.sin(2 * np.pi * f * t) + 0.25 * np.sin(2 * np.pi * f * 2.001 * t)) * lfo * 0.18
        noise = np.convolve(np.random.default_rng(5).standard_normal(n), np.ones(400) / 400, "same") * 0.6
        out += noise
        fade = np.minimum(1, t / 3.0)
        return out * fade * float(self.cfg["level"]) / (np.abs(out).max() + 1e-9) * 4
