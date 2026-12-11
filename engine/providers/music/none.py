import numpy as np
from engine.providers import Provider, provider


@provider("music", "none", "No music", "Voice and sound effects only.")
class NoMusic(Provider):
    def make(self, total, sr): return np.zeros(int(total * sr) + sr)
