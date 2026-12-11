"""FLUX.1-schnell on Kaggle's free GPUs: newer open image model, sharper detail and better prompt following than SDXL.
Experimental on the free T4 (it is big, so it runs slowly with CPU offload)."""
import json
from engine.providers import provider
from engine.providers.images.kaggle_sdxl import KaggleSDXL


@provider("images", "kaggle_flux", "FLUX schnell on Kaggle (free GPU, experimental)", "Sharper, follows prompts better than SDXL. Slower; may hit Kaggle memory limits.",
          {"style": {"type": "text", "label": "Style added to every prompt", "default": "clean modern 3D render, scientific illustration, bioluminescent glow, dark navy background, high detail"},
           "options": {"type": "number", "label": "Options per scene (best is picked)", "default": 1, "min": 1, "max": 3, "step": 1},
           "steps": {"type": "number", "label": "Steps (schnell is made for 4)", "default": 4, "min": 2, "max": 8, "step": 1}})
class KaggleFlux(KaggleSDXL):
    def start(self, scenes, folder, run_id):
        from engine import kaggle_jobs
        J = self.jobs(scenes)
        if not J: return None
        cells = ["!pip -q install -U diffusers transformers accelerate safetensors sentencepiece protobuf",
                 f'''import torch, os
from diffusers import FluxPipeline
pipe = FluxPipeline.from_pretrained("black-forest-labs/FLUX.1-schnell", torch_dtype=torch.float16)
pipe.enable_sequential_cpu_offload(); pipe.vae.enable_tiling()
JOBS = {json.dumps(J)}
STYLE = {json.dumps(self.cfg["style"])}
os.makedirs("/kaggle/working/art", exist_ok=True)
for name, desc in JOBS.items():
    for k in range({int(self.cfg["options"])}):
        img = pipe(desc + ", " + STYLE, width=768, height=1344, num_inference_steps={int(self.cfg["steps"])}, guidance_scale=0.0,
                   max_sequence_length=256, generator=torch.Generator("cpu").manual_seed(300 + k)).images[0]
        img.save(f"/kaggle/working/art/{{name}}_{{k}}.png"); print("saved", name, k, flush=True)''']
        return {"kernel": kaggle_jobs.push(f"cellshock-{run_id}-art", cells), "jobs": J}
