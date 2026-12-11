"""Real footage fetched by the grabber running on your own PC (YouTube, Reddit, TikTok block cloud computers).
The render waits at "Waiting for footage"; the grabber picks up the shot list, uploads clips + footage.json to the
run's GitHub Release, and nudges the engine to continue."""
import json, os, subprocess
from engine.providers import Provider, provider


@provider("footage", "grabber", "Social footage via your PC (YouTube, Reddit, TikTok)", "Your PC finds and cuts 2-4 s clips. It must be on (or the scheduled grabber running).",
          {"sources": {"type": "text", "label": "Sources, in order (youtube, reddit, tiktok)", "default": "youtube, reddit, tiktok"},
           "youtube_license": {"type": "select", "label": "YouTube clips allowed", "choices": ["any", "creative_commons"], "default": "any"},
           "max_clip": {"type": "number", "label": "Longest clip (seconds)", "default": 4, "min": 2, "max": 6, "step": 0.5},
           "candidates": {"type": "number", "label": "Candidates checked per shot", "default": 5, "min": 1, "max": 10, "step": 1}})
class Grabber(Provider):
    is_footage = True
    is_async = True

    def start(self, scenes, folder, run_id, durs=None):
        shots = [{"scene": i, "text": s["text"], **(s.get("shot") or {}), "seconds": round((durs[i] if durs else 3) + 0.6, 2)}
                 for i, s in enumerate(scenes) if (s.get("shot") or {}).get("query")]
        if not shots: return None
        import time
        return {"kernel": None, "grabber": True, "job": f"{run_id}-{int(time.time())}", "jobs": {str(x["scene"]): x["query"] for x in shots}, "shots": shots, "options": {k: self.cfg[k] for k in self.options}}

    def poll(self, state, folder):
        """Done when the grabber has uploaded footage.json to the run's release."""
        run_id = os.path.basename(folder.rstrip("/"))
        os.makedirs(f"{folder}/grab", exist_ok=True)
        r = subprocess.run(["gh", "release", "download", run_id, "-p", "footage.json", "-D", f"{folder}/grab", "--clobber"], capture_output=True, text=True)
        if r.returncode or not os.path.exists(f"{folder}/grab/footage.json"): return "waiting"
        info = json.load(open(f"{folder}/grab/footage.json"))
        if info.get("job") != state.get("job"): return "waiting"   # footage from an older request
        os.makedirs(f"{folder}/clips", exist_ok=True)
        for c in info.get("clips", []):
            subprocess.run(["gh", "release", "download", run_id, "-p", c["file"], "-D", f"{folder}/clips", "--clobber"], capture_output=True)
            src = f"{folder}/clips/{c['file']}"
            if os.path.exists(src):
                dst = f"{folder}/clips/{int(c['scene']):02d}.mp4"; os.replace(src, dst)
                try:
                    from engine import reframe
                    reframe.reframe_in_place(dst, reframe.detector())   # 9:16 around the people in the shot
                except Exception as e: print("reframe failed, keeping the clip as delivered:", str(e)[:160])
        json.dump(info.get("credits", []), open(f"{folder}/credits.json", "w"))
        return "done"
