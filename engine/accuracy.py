"""How often the production vision check is right, measured on the frozen 40-pair set in calibration/fixed40/ (20 good pairs, 20 bad ones).

  python -m engine.pipeline accuracy        # writes runs/_accuracy.json (fixed40) and runs/_accuracy_clinical.json (the 26-pair clinical set), one line each

For each pair the frame is repeated 3 times and goes through confirm.check_clip, the function a cut clip goes through in production: ONE combined image call (what is
visible, blind) and ONE judge call (is the pair's subject among the visible things), both through engine/vision.py (Claude, Haiku). The pair is predicted
good when the subject verdict is ok (at least 2 of the 3 frames confirm it). A call that failed counts as wrong. 4 pairs are checked at a time."""
import datetime, json, os
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SET = os.path.join(ROOT, "calibration", "fixed40")
OUT = os.path.join(ROOT, "runs", "_accuracy.json")
CLINICAL_SET = os.path.join(ROOT, "calibration", "clinical10")
CLINICAL_OUT = os.path.join(ROOT, "runs", "_accuracy_clinical.json")
CLINICAL_NICHES = ("biotech-lab", "health-medicine")
WORKERS = 4


def check_pair(vis, pair, folder=SET):
    """One row of the result for one pair."""
    from PIL import Image
    from engine import confirm
    folder = pair.get("folder") or folder
    row = {"id": pair["id"], **({"set": pair["set"]} if pair.get("set") else {}), "niche": pair.get("niche"), "expected": pair["expected"], "predicted": None, "subject": None, "target": pair["target"], "things": [], "ok_frames": None, "provider": None}
    try:
        frame = Image.open(os.path.join(folder, pair["frame"])).convert("RGB")
        res = confirm.check_clip(vis, [frame, frame.copy(), frame.copy()], pair["target"], pair.get("subject"))
    except (Exception, SystemExit) as e:
        row["error"] = str(e)[:160]; return row
    row["provider"] = res.get("provider")
    if "error" in res: row["error"] = res["error"]; return row
    row.update({"subject": res["subject"], "predicted": "good" if res["subject"] == "ok" else "bad", "ok_frames": res["ok_frames"]})
    row["things"] = list(dict.fromkeys(t for f in res.get("frames") or [] for t in f.get("things") or []))[:8]
    return row


def summarize(rows, now=None):
    """The runs/_accuracy.json content from the rows (errors count as wrong)."""
    right = lambda r: "error" not in r and r["predicted"] == r["expected"]
    def tally(key):
        out = {}
        for r in rows:
            t = out.setdefault(key(r), {"n": 0, "correct": 0}); t["n"] += 1; t["correct"] += 1 if right(r) else 0
        return out
    correct = sum(1 for r in rows if right(r)); providers = {}
    for r in rows:
        if r.get("provider"): providers[r["provider"]] = providers.get(r["provider"], 0) + 1
    by_expected = {k: {"n": 0, "correct": 0} for k in ("good", "bad")}; by_expected.update(tally(lambda r: r["expected"]))
    return {"t": now or datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), "providers": providers, "pairs": len(rows), "correct": correct,
            "accuracy": round(correct / len(rows), 4) if rows else 0.0, "by_expected": by_expected, "by_niche": tally(lambda r: r["niche"]),
            "errors": sum(1 for r in rows if "error" in r), "rows": rows}


def run(vis, folder=SET, workers=WORKERS):
    pairs = json.load(open(os.path.join(folder, "pairs.json")))["pairs"]
    with ThreadPoolExecutor(workers) as ex: rows = list(ex.map(lambda p: check_pair(vis, p, folder), pairs))
    return summarize(rows)


def clinical_pairs(fixed=SET, clinical=CLINICAL_SET):
    """The clinical set: the 10 positives of calibration/clinical10 plus the fixed40 pairs of the biotech-lab and health-medicine niches (8 good, 8 bad) = 26 pairs."""
    load = lambda folder: json.load(open(os.path.join(folder, "pairs.json")))["pairs"]
    own = [dict(p, set="clinical10", folder=clinical) for p in load(clinical)]
    shared = [dict(p, set="fixed40", folder=fixed) for p in load(fixed) if p.get("niche") in CLINICAL_NICHES]
    return own + shared


def run_clinical(vis, fixed=SET, clinical=CLINICAL_SET, workers=WORKERS):
    pairs = clinical_pairs(fixed, clinical)
    with ThreadPoolExecutor(workers) as ex: rows = list(ex.map(lambda p: check_pair(vis, p), pairs))
    return summarize(rows)


def line(out, name=None):
    be = out["by_expected"]
    return (f"{name + ' ' if name else ''}accuracy {out['correct']}/{out['pairs']} = {out['accuracy']:.1%}; good pairs {be['good']['correct']}/{be['good']['n']}, bad pairs {be['bad']['correct']}/{be['bad']['n']}; "
            f"errors {out['errors']}; providers {out['providers']}")


def main():
    import yaml
    from engine import providers, vision as V
    from engine import usage
    from engine.pipeline import write_json, stage_cost
    cfg = yaml.safe_load(open(os.path.join(ROOT, "studio.yaml")))
    vis = V.Vision(cfg["brain"], primary=providers.get("brain", cfg["brain"], None)); usage.set_stage("accuracy")
    out = run(vis); write_json(OUT, stage_cost("accuracy", out)); print(line(out))
    clin = run_clinical(vis); write_json(CLINICAL_OUT, stage_cost("accuracy", clin)); print(line(clin, "clinical"))
    return out
