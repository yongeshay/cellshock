"""Wan 2.2 (5B) on Kaggle's free GPUs: short moving clips for scenes that ask for one ("clip": "prompt").
Loads in two stages (text encoder first, then the video model) so it fits Kaggle's memory."""
import glob, json, os, shutil
from engine.providers import Provider, provider
from engine import kaggle_jobs


@provider("clips", "kaggle_wan", "Wan 2.2 clips on Kaggle (free GPU)", "2-second AI video clips for up to N scenes. Slow (about 10 min per clip).",
          {"max_clips": {"type": "number", "label": "Max clips per video", "default": 3, "min": 1, "max": 6, "step": 1},
           "steps": {"type": "number", "label": "Quality steps", "default": 30, "min": 15, "max": 50, "step": 1}})
class KaggleWan(Provider):
    def start(self, scenes, folder, run_id):
        J = {f"{i:02d}": s.get("clip") or s.get("art") for i, s in enumerate(scenes) if s.get("clip")}
        if not J:   # no scene asked for a clip: animate the first few scenes' art prompts
            J = {f"{i:02d}": s["art"] for i, s in enumerate(scenes) if s.get("art")}
        J = dict(list(J.items())[: int(self.cfg["max_clips"])])
        if not J: return None
        cells = ["!pip -q install -U diffusers transformers accelerate safetensors ftfy imageio imageio-ffmpeg",
                 f'''import torch, gc, os, json
from diffusers import WanPipeline, AutoencoderKLWan
from diffusers.utils import export_to_video
MODEL = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
CLIPS = {json.dumps(J)}
NEG = "text, watermark, low quality, distorted, people, faces"
enc = WanPipeline.from_pretrained(MODEL, transformer=None, vae=None, torch_dtype=torch.float16).to("cuda")
EMB = {{}}
with torch.no_grad():
    for name, prompt in CLIPS.items():
        pe, ne = enc.encode_prompt(prompt=prompt + ", slow gentle motion, scientific animation", negative_prompt=NEG, do_classifier_free_guidance=True, device="cuda")
        EMB[name] = (pe.cpu(), ne.cpu())
del enc; gc.collect(); torch.cuda.empty_cache()
vae = AutoencoderKLWan.from_pretrained(MODEL, subfolder="vae", torch_dtype=torch.float32)
pipe = WanPipeline.from_pretrained(MODEL, vae=vae, text_encoder=None, tokenizer=None, torch_dtype=torch.float16)
pipe.enable_model_cpu_offload()
try: pipe.vae.enable_tiling()
except Exception: pass
os.makedirs("/kaggle/working/clips", exist_ok=True)
for name, (pe, ne) in EMB.items():
    frames = pipe(prompt_embeds=pe.to("cuda"), negative_prompt_embeds=ne.to("cuda"), height=1280, width=704, num_frames=49,
                  num_inference_steps={int(self.cfg["steps"])}, guidance_scale=5.0, generator=torch.Generator("cpu").manual_seed(7)).frames[0]
    export_to_video(frames, f"/kaggle/working/clips/{{name}}.mp4", fps=24); print("saved", name, flush=True)''']
        return {"kernel": kaggle_jobs.push(f"cellshock-{run_id}-clips", cells), "jobs": J}

    def poll(self, state, folder):
        st, raw = kaggle_jobs.status(state["kernel"])
        if st in ("queued", "running", "unknown"): return "waiting"
        if st == "error": return f"Kaggle clip job failed: {raw}"
        tmp = f"{folder}/kaggle_clips"
        if not kaggle_jobs.download(state["kernel"], tmp, r".*\.mp4$"): return "waiting"
        os.makedirs(f"{folder}/clips", exist_ok=True)
        for p in glob.glob(f"{tmp}/**/*.mp4", recursive=True): shutil.copy(p, f"{folder}/clips/{os.path.basename(p)}")
        return "done"
