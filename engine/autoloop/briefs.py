"""Turns the best teardowns into derived, autonomous runs.  python -m engine.autoloop.briefs [--top 25] [--niches a,b,c] [--dry]

Reads data/autoloop/teardowns/<hash>.json (skips any with an "error" or without a valid reusable_brief), scores each:
    score = velocity_ratio x niche_fit      (niche_fit clamped to 0-1, missing -> 0.5; velocity_ratio missing -> 0)
Only the chosen niches are used (default: the niches in the top 3 of data/autoloop/niches.json; every niche when that file is absent).
Diversity: with 3 niches available no niche gets more than ceil(top/3)+1 briefs; a brief whose angle or hook equals (after normalisation) an already chosen one, or whose hook
shares > 60% of its words with a chosen hook, is dropped. The rest is ranked by score and cut at `top`; fewer is reported as "shortfall".

Niche report mapping (what engine.pipeline.new_derived_run / engine.profiles.from_niche read), from data/autoloop/niches/<slug>.json (or its niches.json entry):
    name      report["name"], else the slug in title case
    tagline   "<name>, explained"
    audience  "<name> viewers (about N people reachable)" from report["audience"]["estimated_total"] (a plain string audience is used as is; no figure -> "<name> viewers")
    rules     generic set + "Write for <audience>."
    banned    []
    voice     the house default (profiles/cellshock.json "voice", fallback DEFAULT_VOICE "af_heart")
Each selected brief becomes runs/run-NNN (new_derived_run; no stage is started) and run.json gets "autoloop": {"hash","score","rank","niche"}.
Writes data/autoloop/briefs.json = {"t","top","selected","shortfall","per_niche","dropped_duplicates"}. --dry selects and writes nothing (no runs, no briefs.json)."""
import argparse, glob, json, math, os, re, sys, time

from engine import pipeline
from engine.autoloop import budget as B

REPO = B.ROOT
DEFAULT_TOP = 25
DEFAULT_VOICE = "af_heart"


def house_voice():
    """The house TTS voice from profiles/cellshock.json, falling back to DEFAULT_VOICE if unreadable."""
    try:
        with open(os.path.join(REPO, "profiles", "cellshock.json"), encoding="utf-8") as f:
            v = json.load(f).get("voice")
        return v if isinstance(v, str) and v.strip() else DEFAULT_VOICE
    except (OSError, ValueError, AttributeError):
        return DEFAULT_VOICE

MAX_OVERLAP = 0.6
RULES = ["Explain real, recent stories in this niche so anyone can follow.", "Use only facts that the source states.", "Say what it is not.", "30-60 seconds."]


def log(*a): print("[briefs]", *a, flush=True)


def slugify(s): return re.sub(r"[^a-z0-9]+", "-", str(s).lower()).strip("-")


def norm(s): return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", str(s or "").lower())).strip()


def _load(path):
    try:
        with open(path) as fh: return json.load(fh)
    except (OSError, ValueError): return None


def _num(x):
    try:
        v = float(x)
    except (TypeError, ValueError): return None
    return v if math.isfinite(v) else None


def score_of(td):
    vr = _num(td.get("velocity_ratio")); vr = 0.0 if vr is None else vr
    nf = _num(td.get("niche_fit")); nf = 0.5 if nf is None else min(1.0, max(0.0, nf))
    return vr * nf


def valid_brief(b):
    return isinstance(b, dict) and bool(str(b.get("hook") or "").strip()) and bool(b.get("scenes") or b.get("beats"))


def load_teardowns(root):
    """[{"hash","niche","score","brief"}] of the usable teardowns."""
    out = []
    for p in sorted(glob.glob(os.path.join(root, "data", "autoloop", "teardowns", "*.json"))):
        td = _load(p)
        if not isinstance(td, dict) or td.get("error") or not valid_brief(td.get("reusable_brief")): continue
        brief = td["reusable_brief"]; niche = brief.get("niche") or td.get("niche")
        if not niche or not slugify(niche): continue
        out.append({"hash": td.get("hash") or os.path.splitext(os.path.basename(p))[0], "niche": str(niche), "score": score_of(td), "brief": brief})
    return out


def default_niches(root):
    doc = _load(os.path.join(root, "data", "autoloop", "niches.json"))
    rows = (doc or {}).get("niches") if isinstance(doc, dict) else None
    return [r.get("slug") or slugify(r.get("name")) for r in (rows or [])[:3] if isinstance(r, dict) and (r.get("slug") or r.get("name"))]


def niche_report(root, slug):
    r = _load(os.path.join(root, "data", "autoloop", "niches", slug + ".json"))
    if not isinstance(r, dict):
        doc = _load(os.path.join(root, "data", "autoloop", "niches.json")) or {}
        r = next((x for x in doc.get("niches", []) if isinstance(x, dict) and (x.get("slug") == slug or slugify(x.get("name")) == slug)), None) if isinstance(doc, dict) else None
    return r if isinstance(r, dict) else {}


def map_niche_report(report, slug):
    """The niche_report new_derived_run / from_niche expect (mapping documented in the module docstring)."""
    report = report if isinstance(report, dict) else {}
    name = str(report.get("name") or " ".join(w.capitalize() for w in slug.split("-")))
    aud = report.get("audience")
    if isinstance(aud, dict):
        n = _num(aud.get("estimated_total")); audience = f"{name} viewers (about {int(n):,} people reachable)" if n else f"{name} viewers"
    elif isinstance(aud, str) and aud.strip(): audience = aud.strip()
    else: audience = f"{name} viewers"
    return {"name": name, "tagline": f"{name}, explained", "audience": audience, "rules": [*RULES, f"Write for {audience}."], "banned": [], "voice": house_voice()}


def _words(s): return set(norm(s).split())


def is_duplicate(brief, chosen):
    a, h = norm(brief.get("angle")), norm(brief.get("hook")); hw = _words(brief.get("hook"))
    for c in chosen:
        if h and h == norm(c.get("hook")): return True
        if a and a == norm(c.get("angle")): return True
        cw = _words(c.get("hook"))
        if hw and cw and len(hw & cw) / min(len(hw), len(cw)) > MAX_OVERLAP: return True
    return False


def select(items, top=DEFAULT_TOP, niches=None):
    """Ranked, diverse selection. Returns (selected rows with rank, dropped_duplicates, available niche slugs)."""
    wanted = {slugify(n) for n in niches} if niches else None
    pool = [i for i in items if wanted is None or slugify(i["niche"]) in wanted]
    pool.sort(key=lambda i: (-i["score"], i["hash"]))
    avail = {slugify(i["niche"]) for i in pool}
    cap = math.ceil(top / 3) + 1 if len(avail) >= 3 else None
    sel, dups, per = [], 0, {}
    for i in pool:
        if len(sel) >= top: break
        if is_duplicate(i["brief"], [s["brief"] for s in sel]): dups += 1; continue
        n = slugify(i["niche"])
        if cap and per.get(n, 0) >= cap: continue
        per[n] = per.get(n, 0) + 1; sel.append({**i, "rank": len(sel) + 1})
    return sel, dups, sorted(avail)


def _dump(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True); tmp = f"{path}.tmp-{os.getpid()}"
    with open(tmp, "w") as fh: json.dump(obj, fh, indent=2); fh.write("\n")
    os.replace(tmp, path)


def run(top=DEFAULT_TOP, root=REPO, niches=None, dry=False):
    """Returns [{"rank","hash","niche","score","run_id"}]; run_id is None with dry."""
    niches = list(niches) if niches else default_niches(root)
    sel, dups, avail = select(load_teardowns(root), top, niches or None)
    out = []
    for s in sel:
        slug = slugify(s["niche"]); rid = None
        if not dry:
            rid = pipeline.new_derived_run(s["brief"], niche_report=map_niche_report(niche_report(root, slug), slug), settings=None)
            r = pipeline.Run(rid); r.d["autoloop"] = {"hash": s["hash"], "score": s["score"], "rank": s["rank"], "niche": s["niche"]}; r.save()
        out.append({"rank": s["rank"], "hash": s["hash"], "niche": s["niche"], "score": round(s["score"], 6), "run_id": rid})
    per = {}
    for o in out: per[slugify(o["niche"])] = per.get(slugify(o["niche"]), 0) + 1
    shortfall = max(0, top - len(out))
    if shortfall: log(f"shortfall: {len(out)} of {top} briefs ({len(avail)} niche(s) available, {dups} duplicates dropped)")
    if not dry:
        _dump(os.path.join(root, "data", "autoloop", "briefs.json"), {"t": int(time.time()), "top": top, "selected": out, "shortfall": shortfall, "per_niche": per, "dropped_duplicates": dups})
    log(("would select" if dry else "created"), len(out), "brief(s)")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m engine.autoloop.briefs", description="Create derived runs from the best teardowns.")
    ap.add_argument("--top", type=int, default=DEFAULT_TOP); ap.add_argument("--niches", default=""); ap.add_argument("--dry", action="store_true")
    a = ap.parse_args(argv)
    rows = run(a.top, REPO, [n for n in a.niches.split(",") if n.strip()] or None, a.dry)
    for r in rows: print(f"{r['rank']:>2}  {r['score']:>10.4f}  {r['niche']}  {r['hash']}  {r['run_id'] or '-'}")
    return 0


if __name__ == "__main__": sys.exit(main())
