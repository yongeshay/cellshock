"""Real music tracks made with an open AI music model (MusicGen) and kept in engine/music/. Looped with a crossfade."""
import os
import numpy as np, soundfile as sf
from engine.providers import Provider, provider

DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "music")
TRACKS = sorted(f[:-4] for f in os.listdir(DIR) if f.endswith(".ogg")) if os.path.isdir(DIR) else ["lofi"]


@provider("music", "library", "Music library (AI-made tracks)", "Produced tracks made with MusicGen. Add .ogg files to engine/music to grow the library.",
          {"track": {"type": "select", "label": "Track", "choices": TRACKS, "default": "lofi" if "lofi" in TRACKS else TRACKS[0]},
           "level": {"type": "number", "label": "Music volume", "default": 0.15, "min": 0, "max": 0.5, "step": 0.01}})
class Library(Provider):
    def path(self): return os.path.join(DIR, f"{self.cfg['track']}.ogg")

    def make(self, total, sr):
        m, msr = sf.read(self.path())
        if m.ndim > 1: m = m.mean(1)
        m = np.interp(np.linspace(0, len(m) - 1, int(len(m) * sr / msr)), np.arange(len(m)), m); m /= np.abs(m).max() + 1e-9
        n = int(total * sr) + sr; xf = int(1.5 * sr); out = m.copy()
        while len(out) < n:
            fade = np.linspace(0, 1, xf); out[-xf:] = out[-xf:] * (1 - fade) + m[:xf] * fade; out = np.concatenate([out, m[xf:]])
        return out[:n] * float(self.cfg["level"])
