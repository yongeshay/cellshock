"""SDXL on Kaggle's free GPUs: one illustration per scene (plus an optional second image that switches in on a cue word)."""
import glob, json, os, shutil
from engine.providers import Provider, provider
from engine import kaggle_jobs


@provider("images", "kaggle_sdxl", "SDXL on Kaggle (free GPU)", "Free open-source images. Kaggle's queue can take from minutes to hours.",
          {"style": {"type": "text", "label": "Style added to every prompt", "default": "clean modern 3D render, scientific illustration, bioluminescent glow, dark navy background, high detail"},
           "options": {"type": "number", "label": "Options per scene (best is picked)", "default": 2, "min": 1, "max": 4, "step": 1},
           "steps": {"type": "number", "label": "Quality steps", "default": 32, "min": 15, "max": 50, "step": 1},
           "lora": {"type": "text", "label": "Brand style (Kaggle LoRA path, optional)", "default": ""}})
class KaggleSDXL(Provider):
    def jobs(self, scenes):
        J = {}
        for i, s in enumerate(scenes):
            if s.get("art"): J[f"{i:02d}a"] = s["art"]
            if (s.get("art2") or {}).get("prompt"): J[f"{i:02d}b"] = s["art2"]["prompt"]
        return J

    def start(self, scenes, folder, run_id):
        J = self.jobs(scenes)
        if not J: return None
        cells = ["!pip -q install -U diffusers transformers accelerate safetensors",
                 f'''import torch, os, json
from diffusers import StableDiffusionXLPipeline, AutoencoderKL
vae = AutoencoderKL.from_pretrained("madebyollin/sdxl-vae-fp16-fix", torch_dtype=torch.float16)
pipe = StableDiffusionXLPipeline.from_pretrained("stabilityai/stable-diffusion-xl-base-1.0", vae=vae, torch_dtype=torch.float16, variant="fp16", use_safetensors=True)
pipe.enable_model_cpu_offload()
LORA = {json.dumps(self.cfg.get("lora") or "")}
if LORA and os.path.exists(LORA): pipe.load_lora_weights(LORA); print("brand style loaded")
JOBS = {json.dumps(J)}
STYLE = {json.dumps(self.cfg["style"])}
NEG = "text, letters, words, watermark, logo, blurry, people, faces, hands, low quality, deformed"
os.makedirs("/kaggle/working/art", exist_ok=True)
for name, desc in JOBS.items():
    for k in range({int(self.cfg["options"])}):
        img = pipe(prompt=desc + ", " + STYLE, negative_prompt=NEG, width=768, height=1344, num_inference_steps={int(self.cfg["steps"])},
                   guidance_scale=6.5, generator=torch.Generator("cpu").manual_seed(300 + k)).images[0]
        img.save(f"/kaggle/working/art/{{name}}_{{k}}.png"); print("saved", name, k, flush=True)''']
        kid = kaggle_jobs.push(f"cellshock-{run_id}-art", cells)
        return {"kernel": kid, "jobs": J}

    def poll(self, state, folder):
        """Returns 'waiting', 'done' or an error message."""
        st, raw = kaggle_jobs.status(state["kernel"])
        if st in ("queued", "running", "unknown"): return "waiting"
        if st == "error": return f"Kaggle image job failed: {raw}"
        tmp = f"{folder}/kaggle_art"
        if not kaggle_jobs.download(state["kernel"], tmp, r".*\.png$"): return "waiting"
        os.makedirs(f"{folder}/art", exist_ok=True)
        for name in state["jobs"]:
            opts = sorted(glob.glob(f"{tmp}/**/{name}_*.png", recursive=True))
            if opts:
                best = pick_best(opts)
                shutil.copy(best, f"{folder}/art/{name}.png")
                for k, o in enumerate(opts): shutil.copy(o, f"{folder}/art/{name}_opt{k}.png")
        return "done"


def pick_best(paths):
    """Vera's quick taste check: prefer images with good contrast, colour and detail, not too dark."""
    from PIL import Image, ImageStat, ImageFilter
    def score(p):
        im = Image.open(p).convert("RGB").resize((192, 336)); st = ImageStat.Stat(im)
        bright = sum(st.mean) / 3; contrast = sum(st.stddev) / 3
        sat = ImageStat.Stat(im.convert("HSV")).mean[1]
        edges = ImageStat.Stat(im.convert("L").filter(ImageFilter.FIND_EDGES)).mean[0]
        return contrast * 1.0 + sat * 0.4 + edges * 1.5 - abs(bright - 70) * 0.6
    return max(paths, key=score)
