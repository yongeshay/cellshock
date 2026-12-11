"""Chatterbox on Kaggle's free GPUs: a more natural, expressive open-source voice. Runs as a Kaggle job, so the render waits for it."""
import glob, json, os, shutil
from engine.providers import Provider, provider
from engine import kaggle_jobs


@provider("voice", "kaggle_chatterbox", "Chatterbox on Kaggle (natural, free GPU)", "Most human-sounding free option. Adds Kaggle queue time to each render.",
          {"exaggeration": {"type": "number", "label": "Expressiveness", "default": 0.5, "min": 0.25, "max": 1.0, "step": 0.05},
           "cfg_weight": {"type": "number", "label": "Pace control (lower = slower, calmer)", "default": 0.5, "min": 0.2, "max": 0.8, "step": 0.05},
           "voice_sample": {"type": "text", "label": "Voice sample URL (optional .wav to copy a voice you own)", "default": ""}})
class KaggleChatterbox(Provider):
    is_async = True

    def start(self, scenes, folder, run_id):
        from engine.speech import speakable
        lines = [speakable(s["text"]) for s in scenes]
        cells = ["!pip -q install chatterbox-tts",
                 f'''import torch, torchaudio as ta, os, json, urllib.request
from chatterbox.tts import ChatterboxTTS
m = ChatterboxTTS.from_pretrained(device="cuda")
LINES = {json.dumps(lines)}
SAMPLE = {json.dumps(self.cfg.get("voice_sample") or "")}
ref = None
if SAMPLE: urllib.request.urlretrieve(SAMPLE, "/kaggle/working/ref.wav"); ref = "/kaggle/working/ref.wav"
os.makedirs("/kaggle/working/voice", exist_ok=True)
for i, t in enumerate(LINES):
    kw = dict(exaggeration={float(self.cfg["exaggeration"])}, cfg_weight={float(self.cfg["cfg_weight"])})
    if ref: kw["audio_prompt_path"] = ref
    torch.manual_seed(7); wav = m.generate(t, **kw)
    ta.save(f"/kaggle/working/voice/vo_{{i}}.wav", wav, m.sr); print("saved", i, flush=True)''']
        return {"kernel": kaggle_jobs.push(f"cellshock-{run_id}-voice", cells), "jobs": {str(i): l for i, l in enumerate(lines)}}

    def poll(self, state, folder):
        st, raw = kaggle_jobs.status(state["kernel"])
        if st in ("queued", "running", "unknown"): return "waiting"
        if st == "error": return f"Kaggle voice job failed: {raw}"
        tmp = f"{folder}/kaggle_voice"
        if not kaggle_jobs.download(state["kernel"], tmp, r".*\.wav$"): return "waiting"
        os.makedirs(f"{folder}/voice", exist_ok=True)
        for p in glob.glob(f"{tmp}/**/vo_*.wav", recursive=True): shutil.copy(p, f"{folder}/voice/{os.path.basename(p)}")
        return "done"
