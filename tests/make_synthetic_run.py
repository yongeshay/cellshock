"""Writes a 10-beat synthetic brief as a run that is waiting for approval, to exercise real clip retrieval end to end.

  python tests/make_synthetic_run.py run-009     then dispatch stage=approve for that run (or run it locally)
Footage comes from Pexels, then Pixabay (when their keys are set), then the Internet Archive, 12 candidates per beat."""
import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from engine import pipeline  # noqa: E402

BEATS = [("A honey bee lands on a flower and gathers pollen.", "honey bee collecting pollen on a flower", "honey bee flower", "bee"),
         ("Ocean waves roll in and break on a sandy beach.", "ocean waves breaking on a sandy beach", "ocean waves beach", "waves"),
         ("A steam locomotive pulls a train along the track.", "steam locomotive pulling a train", "steam locomotive", "locomotive"),
         ("A waterfall pours over rocks in a green forest.", "waterfall flowing over rocks in a forest", "waterfall", "waterfall"),
         ("A rocket lifts off from its launch pad.", "rocket lifting off from a launch pad", "rocket launch", "rocket"),
         ("A hummingbird hovers while it feeds.", "hummingbird hovering at a feeder", "hummingbird", "hummingbird"),
         ("Wind turbines turn slowly above an open field.", "wind turbines rotating in a field", "wind turbine", "turbines"),
         ("An elephant walks through dry grass.", "elephant walking through dry grass", "elephant walking", "elephant"),
         ("A jellyfish drifts through dark water.", "jellyfish swimming in dark water", "jellyfish", "jellyfish"),
         ("Snow falls quietly on the trees.", "snow falling on trees", "snowfall", "snow")]


def main(rid):
    settings = {"render": {"format": "footage", "captions": "minimal"}, "footage": {"provider": "stock", "sources": "pexels, pixabay, mixkit, archive", "science_sources": "pexels, pixabay, mixkit, archive", "candidates": 12}}
    run = pipeline.Run(rid, create=True, topic="Synthetic 10-beat brief (clip retrieval test)", settings=settings)
    facts = [b[1] for b in BEATS]
    run.stage("research", "done", {"picked": {"title": "Synthetic brief: ten plain shots", "source": "test", "url": "", "facts": facts}, "candidates": [], "sources": []})
    hooks = [{"id": "A", "text": BEATS[0][0]}]
    run.stage("ideas", "done", {"hooks": hooks, "angle": "retrieval test"})
    scenes = [{"text": text, "target": target, "subject": subject, "shot": {"query": q, "alts": [], "science": False}, "overlays": [], "sfx": []} for text, target, q, subject in BEATS]
    words = sum(len(s["text"].split()) for s in scenes)
    run.stage("script", "done", {"hooks": hooks, "scenes": scenes, "words": words, "seconds": round(words / 2.6), "format": "footage"})
    run.stage("approval", "waiting", {}); run.event("you", "Synthetic brief is waiting for approval", need="you")
    print("wrote", run.path)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "run-009")
