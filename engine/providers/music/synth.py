"""Original background music synthesized from scratch (no licensing issues): a soft chord pad plus a light beat."""
import numpy as np
from engine.providers import Provider, provider

MOODS = {"curious": [[220, 261.6, 329.6], [174.6, 220, 261.6], [130.8, 196, 261.6], [196, 246.9, 293.7]],
         "hopeful": [[261.6, 329.6, 392], [196, 246.9, 293.7], [220, 261.6, 329.6], [174.6, 220, 261.6]],
         "tense": [[220, 261.6, 329.6], [207.7, 261.6, 311.1], [174.6, 220, 261.6], [164.8, 207.7, 246.9]]}


@provider("music", "synth", "Synth bed (original, free)", "Made from scratch each time. No copyright risk.",
          {"mood": {"type": "select", "label": "Mood", "choices": list(MOODS), "default": "curious"},
           "bpm": {"type": "number", "label": "Tempo (BPM)", "default": 96, "min": 70, "max": 130, "step": 1},
           "beat": {"type": "bool", "label": "Kick drum", "default": True},
           "level": {"type": "number", "label": "Music volume", "default": 0.22, "min": 0, "max": 0.6, "step": 0.02}})
class Synth(Provider):
    def make(self, total, sr):
        n = int(total * sr) + sr; bpm = float(self.cfg["bpm"]); chords = MOODS[self.cfg["mood"]]
        bar = 60 / bpm * 4; music = np.zeros(n)
        for k in range(int(total / bar) + 2):
            s0 = int(k * bar * sr); x = np.arange(int(bar * sr)) / sr; e = np.minimum(1, x / .6) * np.minimum(1, (bar - x) / .6)
            for f in chords[k % 4]:
                tone = (np.sin(2 * np.pi * f * x) + .3 * np.sin(2 * np.pi * 2 * f * x + 1)) * e * .12
                music[s0:s0 + len(x)] += tone[:max(0, n - s0)]
        if self.cfg["beat"]:
            for k in range(int(total / (60 / bpm)) + 1):
                s0 = int(k * 60 / bpm * sr); L = int(.25 * sr)
                if s0 + L >= n: break
                x = np.arange(L) / sr; music[s0:s0 + L] += .35 * np.sin(2 * np.pi * (50 + 60 * np.exp(-x * 30)) * x) * np.exp(-x * 14)
        return music * float(self.cfg["level"])
