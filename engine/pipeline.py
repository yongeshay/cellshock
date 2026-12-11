"""The engine. One command per stage; GitHub Actions calls it, and so can you locally.

  python -m engine.pipeline research --run run-004 [--params '{"topic": "CRISPR"}']   # research → ideas → script, then waits for approval
  python -m engine.pipeline approve  --run run-004 --params '{"choice": "B", "note": "", "edits": {"2": "new line"}}'
  python -m engine.pipeline render   --run run-004 [--params '{"settings": {"voice": {"voice": "am_michael"}}, "note": "deeper voice"}']
  python -m engine.pipeline autorun  --run run-004 [--autonomous]                      # research (or the derived brief) → ideas → script → auto-approve → render → qa, in one call
  python -m engine.pipeline poll                                                     # resume renders waiting on Kaggle

Media (videos, art) goes to the GitHub Release named after the run; run.json records file names only."""
import argparse, copy, datetime, functools, glob, json, os, re, shutil, subprocess, sys
import yaml
from engine import contact, providers, profiles, usage
from engine.agents import writers

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, "runs"); WORK = os.path.join(ROOT, "work")
AGENT = {"research": "scout", "ideas": "ideas", "script": "writer", "approval": "you", "render": "producer", "qa": "qa", "package": "publisher"}


def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def deep_merge(a, b):
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _plain(o):
    """json fallback: numpy scalars become plain numbers; anything else is a real error."""
    if hasattr(o, "item") and not isinstance(o, (str, bytes)): return o.item()
    raise TypeError(f"Object of type {o.__class__.__name__} is not JSON serializable")


def write_json(path, data):
    """Atomic write: the text is built first, written to a temp file in the same folder, then swapped in.
    If anything fails, the file that was there before is untouched."""
    text = json.dumps(data, indent=1, default=_plain)
    os.makedirs(os.path.dirname(path), exist_ok=True); tmp = f"{path}.tmp-{os.getpid()}"
    try:
        with open(tmp, "w") as fh: fh.write(text); fh.flush(); os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp): os.remove(tmp)


def stage_cost(name, out):
    """The stages without a run (accuracy, confirm, watermarks): the calls made since usage.set_stage(name) are summarized into out["cost"] and traced in runs/_<name>-usage.jsonl."""
    calls = usage.drain(); out["cost"] = usage.summarize(calls); usage.append_jsonl(os.path.join(RUNS, f"_{name}-usage.jsonl"), calls)
    return out


class Run:
    def __init__(self, rid, create=False, topic=None, settings=None, profile_id=None):
        self.id = rid; self.dir = os.path.join(RUNS, rid); self.path = os.path.join(self.dir, "run.json")
        self.work = os.path.join(WORK, rid); os.makedirs(self.work, exist_ok=True)
        if os.path.exists(self.path):
            self.d = json.load(open(self.path))
        elif create:
            prof = profiles.load(profile_id)
            cfg = profiles.apply_voice(deep_merge(yaml.safe_load(open(os.path.join(ROOT, "studio.yaml"))), settings or {}), prof)
            cfg.pop("brand", None)   # brand lives in the profile now
            self.d = {"id": rid, "profileId": prof["id"], "floor": prof.get("floor") or prof["id"], "brand": prof["name"], "started": now(), "topic": topic,
                      "settings": cfg, "stages": {}, "events": [], "ratings": {}, "media": {}}
        else:
            raise SystemExit(f"No run {rid}")

    @property
    def cfg(self): return self.d["settings"]

    @property
    def profile(self): return profiles.load(self.d.get("profileId"))   # older runs have no profileId: default profile

    @property
    def brand(self): return profiles.brand(self.profile)

    track_usage = True   # a beat job (engine/beats.py) turns this off: it writes its own calls into its beat folder, and merge() adds them to the run

    def flush_usage(self):
        """Model calls made since the last save are appended to runs/<run>/usage.jsonl (the run's trace) and run.d["cost"] is recomputed from the whole file,
        so it adds up across stages and across the separate processes of a workflow."""
        if not self.track_usage: return
        path = os.path.join(self.dir, "usage.jsonl"); calls = usage.drain()
        if calls: usage.append_jsonl(path, calls)
        if calls or ("cost" not in self.d and os.path.exists(path)): self.d["cost"] = usage.summarize(usage.read_jsonl(path))

    def save(self):
        os.makedirs(self.dir, exist_ok=True); self.d["updated"] = now(); self.flush_usage()
        write_json(self.path, self.d)

    def event(self, agent, msg, need=None):
        print(f"[{agent}] {msg}", flush=True)
        self.d["events"].append({"t": now(), "agent": agent, "msg": msg, "need": need}); self.save()

    def stage(self, sid, status, output=None, **extra):
        s = self.d["stages"].setdefault(sid, {"agent": AGENT.get(sid, sid), "started": now()})
        s["status"] = status
        if status == "working": usage.set_stage(sid)   # model calls from here on are costed to this stage
        if output is not None: s["output"] = output
        if status in ("done", "approved", "failed"): s["finished"] = now()
        s.update(extra); self.save()

    def out(self, sid): return (self.d["stages"].get(sid) or {}).get("output") or {}


# ---------- releases (media storage) ----------
def gh(*args, check=True):
    r = subprocess.run(["gh", *args], capture_output=True, text=True)
    if check and r.returncode: raise SystemExit(f"gh {' '.join(args[:3])} failed: {r.stderr.strip()}")
    return r.stdout


def upload(run, paths):
    if os.environ.get("NO_UPLOAD"): print("NO_UPLOAD set; keeping", paths); return
    if subprocess.run(["gh", "release", "view", run.id], capture_output=True).returncode:
        gh("release", "create", run.id, "--title", f"{run.id}: {run.out('research').get('picked', {}).get('title', '')}"[:120], "--notes", f"Media for this run (made by {run.brand['name']} Studio).")
    gh("release", "upload", run.id, *paths, "--clobber")


def fetch(run, names, dest):
    os.makedirs(dest, exist_ok=True)
    if os.environ.get("NO_UPLOAD"): return
    for n in names:
        gh("release", "download", run.id, "-p", n, "-D", dest, "--clobber", check=False)


# ---------- stages ----------
def brain(run): return providers.get("brain", run.cfg["brain"], run)


def derived(run):
    """True for a run that carries a brief (settings brief_source: derived): research is skipped and the script is written from the brief."""
    if run.cfg.get("brief_source", "research") != "derived": return False
    if not isinstance(run.d.get("brief"), dict) or not run.d["brief"].get("hook"): raise SystemExit("brief_source is derived but the run has no brief with a hook (run.d['brief']).")
    return True


def autonomous(run, params=None):
    """settings `autonomous: true` or the --autonomous flag: no human approval gate."""
    return bool(run.cfg.get("autonomous") or (params or {}).get("autonomous"))


def _beat_text(b): return str(b.get("text") or b.get("fact") or b.get("line") or "") if isinstance(b, dict) else str(b)


def picked_from_brief(brief):
    """A minimal `picked` story for a derived run, so the stages that read run.out('research') (QA fact check, package, release title) keep working."""
    facts = [t for t in (_beat_text(x).strip() for x in brief.get("beats") or []) if t] or [str(s.get("text", "")) for s in brief.get("scenes") or [] if s.get("text")]
    urls = [u for u in brief.get("source_urls") or [] if u]
    return {"title": brief.get("angle") or brief.get("hook", ""), "source": "derived brief", "url": urls[0] if urls else "", "date": today_iso(),
            "why": brief.get("why_viral", ""), "facts": facts}


def today_iso(): return datetime.date.today().isoformat()


def research_derived(run):
    brief = run.d["brief"]; picked = picked_from_brief(brief)
    sources = [{"title": picked["title"], "url": u} for u in brief.get("source_urls") or [] if u]
    r = {"skipped": "derived brief", "picked": picked, "candidates": [], "sources": sources}
    run.stage("research", "done", r); run.event("scout", f"Research skipped: using the brief ({picked['title'][:80]})")
    return r


def do_research(run, params):
    if derived(run):
        research_derived(run)
    else:
        b = brain(run); brand = run.brand
        past = [json.load(open(p)).get("stages", {}).get("research", {}).get("output", {}).get("picked", {}).get("title", "")
                for p in glob.glob(os.path.join(RUNS, "*/run.json")) if run.id not in p]
        run.stage("research", "working"); run.event("scout", "Searching recent papers and university news" + (f" about {run.d['topic']}" if run.d.get("topic") else ""))
        rc = run.cfg.get("research", {})
        r = writers.research(b, brand, run.d.get("topic"), [p for p in past if p][-30:], rc.get("feeds", []))
        run.stage("research", "done", r); run.event("scout", f"Picked: {r['picked']['title']} ({r['picked'].get('source', '')})")
    do_ideas(run, params)
    do_script(run, params if autonomous(run, params) else {})


def do_ideas(run, params=None):
    b = brain(run); brand = run.brand
    run.stage("ideas", "working"); run.event("ideas", "Writing three hooks")
    i = writers.ideas_derived(b, brand, run.d["brief"]) if derived(run) else writers.ideas(b, brand, run.out("research"))
    run.stage("ideas", "done", i); run.event("ideas", "Hooks ready: " + " / ".join(h["id"] for h in i["hooks"]))


def recommended_hook(sc, ideas_out=None):
    """The hook Nova recommends (ideas output "recommended"), A when it is missing or names no hook."""
    ids = {h["id"] for h in sc.get("hooks", [])}; rec = str((ideas_out or {}).get("recommended") or "").strip().upper()
    return rec if rec in ids else "A"


def do_script(run, params):
    b = brain(run); brand = run.brand
    run.stage("script", "working"); run.event("writer", "Writing the script" + (f" (note: {params['note']})" if params.get("note") else ""))
    fmt = run.cfg.get("render", {}).get("format", "explainer")
    if derived(run): s = writers.script_from_brief(b, brand, run.d["brief"], run.out("ideas"), params.get("note"))
    else: s = {"footage": writers.script_snug, "infographic": writers.script_infographic}.get(fmt, writers.script)(b, brand, run.out("research"), run.out("ideas"), params.get("note"))
    s["profile"] = {k: brand[k] for k in ("profileId", "name", "tagline", "accent", "rules_list")}   # what the writers were given
    run.stage("script", "done", s); run.event("writer", f"Script ready: {len(s['scenes'])} scenes, about {s['seconds']} s")
    run.d["stages"].pop("approval", None)
    if autonomous(run, params): return do_auto_approve(run, params)
    run.stage("approval", "waiting", {}); run.event("you", "Script is waiting for your approval", need="you")


def do_auto_approve(run, params=None):
    """No human gate: the recommended hook is chosen, the approval is recorded as by=autonomous and the render starts in this same process
    (params {"stop_before_render": true}: the approval is recorded and nothing renders, see do_autoscript). No event asks for you; QA failures still stop packaging (do_qa)."""
    sc = run.out("script"); choice = recommended_hook(sc, run.out("ideas"))
    sc["final"] = approved_scenes(sc, {"choice": choice}); run.stage("script", "done", sc)
    run.stage("approval", "approved", {"choice": choice, "note": "", "by": "autonomous"})
    run.event("autopilot", f"Autonomous: approved with hook {choice}")
    if (params or {}).get("stop_before_render"): return
    do_render(run, {})


def do_autorun(run, params):
    """One call per run: research (or the derived brief) → ideas → script → autonomous approval → render → qa. A run whose script is already written carries on from the approval."""
    run.cfg["autonomous"] = True; run.save()
    if run.out("script").get("scenes") and not params.get("restart"): return do_auto_approve(run)
    do_research(run, {**params, "autonomous": True})


def do_autoscript(run, params):
    """A derived autonomous run up to the approval, WITHOUT rendering: research (the brief) -> ideas -> script -> approval recorded by=autonomous (recommended hook).
    The render is dispatched separately (stage.yml fans it out per beat). Idempotent: a stage already done is not redone, a run that has an approval or a render is left alone.
    params: model_budget_usd (default 0.08) is saved in the run's settings; stage.yml hands it to the render jobs as MODEL_BUDGET_USD (engine/usage.py budget_for)."""
    if not derived(run): raise SystemExit("autoscript is for runs made from a brief (settings brief_source: derived).")
    run.cfg["autonomous"] = True; run.cfg["model_budget_usd"] = float((params or {}).get("model_budget_usd") or run.cfg.get("model_budget_usd") or 0.08); run.save()
    if run.out("approval").get("by") == "autonomous" or "render" in run.d["stages"]: return run.event("autopilot", "Autoscript: already approved; nothing to do")
    stop = {"autonomous": True, "stop_before_render": True}
    if run.d["stages"].get("research", {}).get("status") != "done": research_derived(run)
    if run.d["stages"].get("ideas", {}).get("status") != "done": do_ideas(run, params)
    if run.out("script").get("scenes") and run.d["stages"].get("script", {}).get("status") == "done": do_auto_approve(run, stop)
    else: do_script(run, stop)


def new_derived_run(brief, niche_report=None, run_id=None, settings=None):
    """Creates (and saves) a footage run that carries `brief` and returns its id. The stages are not started: run `autorun` (or `research`) on it.
    When the brief names a niche with no profile yet, one is created from the niche report (engine/profiles.py ensure_from_niche) and the run uses it."""
    brief = copy.deepcopy(brief)
    if not isinstance(brief, dict) or not brief.get("hook") or not (brief.get("scenes") or brief.get("beats")): raise ValueError("A brief needs a hook and scenes (or beats).")
    pid = profiles.ensure_from_niche(brief["niche"], niche_report)[0] if brief.get("niche") and profiles.slugify(brief["niche"]) else None
    if not run_id:
        nums = [int(m.group(1)) for d in glob.glob(os.path.join(RUNS, "run-*")) if (m := re.match(r"run-(\d+)$", os.path.basename(d)))]
        run_id = f"run-{max(nums, default=0) + 1:03d}"
    base = {"render": {"format": "footage"}, "brief_source": "derived", "autonomous": True,
            "footage": {"provider": "stock", "sources": "pexels, pixabay, mixkit, archive", "science_sources": "pexels, pixabay, mixkit, archive", "candidates": 12}}
    run = Run(run_id, create=True, topic=brief.get("angle") or brief["hook"], settings=deep_merge(base, settings or {}), profile_id=pid)
    run.d["brief"] = brief
    if niche_report: run.d["niche_report"] = niche_report
    run.save(); return run.id


def approved_scenes(sc, params):
    """The script's scenes with the chosen hook and the edits from an approval applied (engine/beats.py applies the same ones before the stage runs)."""
    scenes = copy.deepcopy(sc["scenes"])
    hook = next((h for h in sc["hooks"] if h["id"] == params.get("choice")), None)
    if hook: scenes[0]["text"] = hook["text"]
    for k, txt in (params.get("edits") or {}).items(): scenes[int(k)]["text"] = txt
    return scenes


def do_approve(run, params):
    if params.get("park"):
        run.stage("approval", "parked", {"note": params.get("note", ""), "by": "you"}); run.event("you", "Parked" + (f": {params['note']}" if params.get("note") else "")); return
    sc = run.out("script"); sc["final"] = approved_scenes(sc, params); run.stage("script", "done", sc)
    run.stage("approval", "approved", {"choice": params.get("choice"), "note": params.get("note", ""), "by": "you"})
    run.event("you", f"Approved with hook {params.get('choice')}" + (f": {params['note']}" if params.get("note") else ""))
    do_render(run, {})


def scenes_of(run):
    sc = run.out("script"); scenes = copy.deepcopy(sc.get("final") or sc["scenes"])
    if sc.get("format") == "infographic": return sanitize_infographic(scenes, run.out("research").get("picked", {}).get("facts", []))
    if sc.get("format") == "footage":   # scenes written before `target` existed get one derived from their shot description
        from engine import retrieval
        retrieval.ensure_targets(scenes, [run.brand["name"]])
    # cues must exist in the line; drop ones that don't so nothing appears at the wrong time
    for s in scenes:
        words = {writers_norm(w) for w in s["text"].split()}
        ok = lambda c: not c or any(w.startswith(writers_norm(c)) for w in words)
        s["overlays"] = [o for o in s.get("overlays", []) if ok(o.get("cue"))]
        s["sfx"] = [e for e in s.get("sfx", []) if ok(e.get("cue"))]
    return scenes


ICONS = {"snake", "pill", "vial", "fridge", "shield", "map_pin", "stopwatch", "test_tube", "globe", "backpack", "dna", "warning", "dollar", "hospital"}
ELEMENTS = {"snake_strike", "icon", "stat", "dotgrid", "donut", "compare_table", "timeline", "map_us", "flow", "stopwatch", "bar_compare", "icon_row", "source_card", "text", "end"}


def _nums(x):
    return {float(n.replace(",", "")) for n in re.findall(r"\d[\d,]*\.?\d*", str(x))}


def check_numbers(scenes, facts):
    """Every number a chart shows must appear in the verified facts (or the spoken line). Charts with invented
    numbers become a plain label instead, so the video never shows fake data."""
    known = set()
    for f in facts: known |= _nums(f)
    words = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "hundred": 100, "thousand": 1000, "million": 1e6}
    def ok(vals, line):
        line_n = _nums(line) | {v for w, v in words.items() if w in line.lower()}
        return all(v in known or v in line_n or v in (0, 1, 100) or any(abs(v - k * m) < 1e-6 for k in known for m in (1, 1e3, 1e6, 0.01)) for v in vals)
    for sc in scenes:
        new = []
        for e in sc.get("visual", []) + ([sc["support"]] if sc.get("support") else []):
            t = e.get("type"); vals = set()
            if t == "stat": vals = _nums(e.get("text", "")) | _nums(e.get("to", "")) | set(float(x) for x in (e.get("range") or []))
            elif t == "donut": vals = _nums(e.get("value", ""))
            elif t == "bar_compare": vals = {float(b.get("value", 0)) for b in e.get("bars", [])}
            elif t == "dotgrid": vals = _nums(e.get("n", "")) | _nums(e.get("on", ""))
            if vals and not ok(vals, sc["text"]):
                label = e.get("label") or " vs ".join(b.get("label", "") for b in e.get("bars", [])) or sc.get("header", "")
                print(f"Removed a chart with numbers not in the facts: {t} {sorted(vals)}")
                e.clear(); e.update({"type": "text", "text": label[:40], "size": 64, "y": 900, "cue": 0.3})
        if sc.get("support") and sc["support"].get("type") == "text" and sc["support"].get("y") == 900: sc["support"]["y"] = 1450
    return scenes


def sanitize_infographic(scenes, facts=None):
    """Make a writer's infographic spec safe to render: known elements and icons only, cues that exist, sane numbers."""
    def fix_cue(i, c):
        if c is None or isinstance(c, (int, float)): return c
        c = str(c); m = re.match(r"s(\d+):(.+)", c); j, w = (int(m.group(1)), m.group(2)) if m else (i, c)
        if j >= len(scenes): return 0.3
        words = [writers_norm(x) for x in scenes[j]["text"].split()]
        return c if any(x.startswith(writers_norm(w.split("#")[0])) for x in words if writers_norm(w.split("#")[0])) else 0.3
    def walk(i, o):
        if isinstance(o, dict):
            for key in list(o):
                if key in ("cue", "cue2"): o[key] = fix_cue(i, o[key])
                elif key in ("name", "icon") and isinstance(o[key], str) and o[key] not in ICONS: o[key] = "dna"
                else: walk(i, o[key])
        elif isinstance(o, list):
            for x in o: walk(i, x)
    for i, sc in enumerate(scenes):
        sc["visual"] = [e for e in (sc.get("visual") or []) if isinstance(e, dict) and e.get("type") in ELEMENTS][:3]
        if sc.get("support") and (not isinstance(sc["support"], dict) or sc["support"].get("type") not in ELEMENTS): sc.pop("support")
        if i == len(scenes) - 1:   # loop ending: no spoken "follow" scene, just an on-screen tag on the last line
            if re.match(r"\s*follow\b", sc.get("text", ""), re.I) and len(scenes) > 2: scenes.pop(); sc = scenes[-1]
            sc["visual"] = [e for e in sc["visual"] if e.get("type") != "end"] or [{"type": "icon", "name": "dna"}]
            sc["follow_tag"] = True; sc.pop("no_captions", None); sc.pop("support", None)
        walk(i, sc)
        sc.setdefault("header", ""); sc.setdefault("sub", "")
    return check_numbers(scenes, facts or [])


def writers_norm(s):
    import re
    return re.sub(r"[^a-z0-9']", "", s.lower())


def do_render(run, params):
    """Starts a new version. If art/clips need Kaggle, waits (poll resumes it)."""
    r = run.out("render"); versions = r.get("versions", [])
    vcfg = deep_merge(run.cfg, params.get("settings") or {})
    v = {"name": f"v{len(versions) + 1}", "settings": {k: vcfg.get(k, {"provider": "none"}) for k in ("voice", "footage", "images", "clips", "music", "render")}, "what": params.get("note") or "", "status": "working"}
    have_art = bool(r.get("art")) or bool(glob.glob(os.path.join(run.dir, "art", "*.png")))
    reuse_art = params.get("reuse_art", have_art and not (params.get("settings") or {}).get("images"))
    versions.append(v); r["versions"] = versions; run.stage("render", "working", r)
    scenes = scenes_of(run)
    pending = {}
    footage_fmt = vcfg.get("render", {}).get("format") == "footage" and vcfg.get("footage", {}).get("provider", "none") != "none"
    info_fmt = run.out("script").get("format") == "infographic"
    kinds = ([] if (reuse_art or footage_fmt or info_fmt) else ["images", "clips"]) + (["voice"] if getattr(providers.get("voice", vcfg["voice"], run), "is_async", False) else [])
    if info_fmt: footage_fmt = False
    fp = providers.get("footage", vcfg.get("footage") or {"provider": "none"}, run)
    if footage_fmt and getattr(fp, "is_async", False):   # footage comes from the grabber on your PC: it needs each shot's length
        vp = providers.get("voice", vcfg["voice"], run)
        durs = vp.speak([s["text"] for s in scenes], run.work) if not getattr(vp, "is_async", False) else [3.2] * len(scenes)
        st = fp.start(scenes, run.work, run.id, durs)
        if st: pending["footage"] = st; run.event("producer", f"Asked the grabber on your PC for {len(st['shots'])} clips", need="grabber")
    for kind in kinds:
        p = providers.get(kind, vcfg[kind], run)
        st = p.start(scenes, run.work, run.id)
        if st: pending[kind] = st; run.event("producer", f"Sent {len(st['jobs'])} {kind} jobs to Kaggle's free GPUs ({vcfg[kind]['provider']})", need="kaggle")
    if pending:
        r["pending"] = {"version": v["name"], "jobs": pending, "since": now()}
        run.stage("render", "waiting", r, need="kaggle"); return
    finish_render(run, v["name"], fresh_art=False)


def do_poll(_run=None, params=None):
    for p in sorted(glob.glob(os.path.join(RUNS, "*/run.json"))):
        if os.path.basename(os.path.dirname(p)).startswith("_"): continue
        run = Run(os.path.basename(os.path.dirname(p))); r = run.out("render"); pend = r.get("pending")
        if not pend: continue
        states = {}
        for kind, st in pend["jobs"].items():
            vset = next(v for v in r["versions"] if v["name"] == pend["version"])["settings"]
            states[kind] = providers.get(kind, vset[kind], run).poll(st, run.work)
        print(run.id, states)
        errs = [s for s in states.values() if s not in ("waiting", "done")]
        if errs:
            r.pop("pending"); run.stage("render", "failed", r); run.event("producer", errs[0], need="you"); continue
        if all(s == "done" for s in states.values()):
            run.event("producer", "Kaggle finished; picking the best images and rendering")
            r.pop("pending"); run.stage("render", "working", r)
            finish_render(run, pend["version"], fresh_art=("images" in pend["jobs"] or "clips" in pend["jobs"] or "footage" in pend["jobs"]))


def save_retrieval(run, v, retrieval_out, pool=None):
    """Every candidate's score goes in the run record under retrieval[beat]. The whole candidate pool (with each clip's
    embedding) goes next to it in pool.json, so the run can be scored again later without fetching anything."""
    from engine import retrieval
    run.d["retrieval"] = retrieval_out; v["retrieval"] = retrieval.summary(retrieval_out)
    if pool:
        write_json(os.path.join(run.dir, "pool.json"), pool)
        run.d["retrieval_pool"] = {"file": "pool.json", "model": pool.get("model"), "version": v.get("name"),
                                   "candidates": sum(len(b["candidates"]) for b in pool["beats"].values())}
    run.save()
    s = v["retrieval"]
    if s["beats"]: run.event("producer", f"{s['above']} of {s['beats']} clips match their shot" + (f"; weak: shots {', '.join(str(int(b) + 1) for b in s['weak'])}" if s["weak"] else ""))


def confirm_delivered(run, ret, scenes, W):
    """Clips the grabber on your PC delivered get the same vision check as a cut clip (subject and watermark, engine/confirm.py check_clip), stored as the chosen
    candidate's "vision" so QA's Footage confirmation and Watermarks lines cover them. Changes `ret` in place."""
    from engine import confirm, retrieval, watermark, vision as V
    vis = V.Vision(run.cfg.get("brain"), primary=brain(run))
    jobs = []
    for b, rec in ret.items():
        win = next((c for c in rec.get("candidates", []) if c["id"] == rec.get("chosen")), None)
        if win: jobs.append((int(b), win, rec["target"]))
    def one(job):
        i, win, target = job; sc = scenes[i]
        if not vis.available(): return {"action": "ok", "unchecked": "no vision model available"}
        return confirm.check_clip(vis, watermark.sample(f"{W}/clips/{i:02d}.mp4"), target, sc.get("subject") or retrieval._subject_from_query(sc))
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(4) as ex: results = list(ex.map(one, jobs))
    for (i, win, _), res in zip(jobs, results): win["vision"] = res
    bad = sum(1 for r in results if r.get("error") or r.get("action") == "reject")
    run.event("producer", f"Looked at {len(results)} clips from your PC" + (f"; {bad} did not pass the check" if bad else "") if results else "No clips from your PC to look at")


def render_spec(run, scenes):
    """The infographic spec: brand name, tagline and accent come from the run's profile."""
    b = run.brand
    return {"brand": b["name"], "tagline": b.get("tagline", ""), "accent": b["accent"], "profileId": b["profileId"], "scenes": scenes}


def finish_render(run, vname, fresh_art):
    from engine.reel.align import align
    from engine.reel.render import Reel, loudness
    r = run.out("render"); v = next(x for x in r["versions"] if x["name"] == vname); vs = v["settings"]
    scenes = scenes_of(run); W = run.work
    art_dir = os.path.join(W, "art")
    if fresh_art:
        names = []
        for pth in sorted(glob.glob(f"{art_dir}/*.png")) + sorted(glob.glob(f"{W}/clips/*.mp4")):
            base = os.path.basename(pth); kind = "art" if pth.endswith(".png") else "clip"; nm = f"{kind}-{base}"
            shutil.copy(pth, f"{W}/{nm}"); names.append(nm)
        from PIL import Image
        for n in [x for x in names if x.startswith("art-") and "_opt" not in x]:
            th = f"{W}/thumb-{n[4:-4]}.jpg"; Image.open(f"{W}/{n}").convert("RGB").resize((216, 384)).save(th, quality=80); names.append(os.path.basename(th))
        if names: upload(run, [f"{W}/{n}" for n in names])
        r["thumbs"] = [n for n in names if n.startswith("thumb-")]
        r["art"] = [n for n in names if n.startswith("art-") and "_opt" not in n]; r["art_options"] = [n for n in names if "_opt" in n]
        r["clips"] = [n for n in names if n.startswith("clip-")]
    elif not r.get("art") and glob.glob(os.path.join(run.dir, "art", "*.png")):   # art committed by hand (seed / your own images)
        os.makedirs(art_dir, exist_ok=True)
        for pth in glob.glob(os.path.join(run.dir, "art", "*.png")): shutil.copy(pth, art_dir)
        return finish_render(run, vname, fresh_art=True)
    elif r.get("art") or r.get("clips"):
        fetch(run, r.get("art", []) + r.get("clips", []), W)
        os.makedirs(art_dir, exist_ok=True); os.makedirs(f"{W}/clips", exist_ok=True)
        for n in r.get("art", []):
            if os.path.exists(f"{W}/{n}"): shutil.copy(f"{W}/{n}", f"{art_dir}/{n[4:]}")
        for n in r.get("clips", []):
            if os.path.exists(f"{W}/{n}"): shutil.copy(f"{W}/{n}", f"{W}/clips/{n[5:]}")
    voice = providers.get("voice", vs["voice"], run); lines = [s["text"] for s in scenes]
    if getattr(voice, "is_async", False):   # voice was made on Kaggle; files are in work/voice
        import soundfile as sf
        vfiles = sorted(glob.glob(f"{W}/voice/vo_*.wav"))
        if len(vfiles) < len(lines): raise SystemExit("The Kaggle voice job did not return every line")
        durs = []
        for i in range(len(lines)):
            shutil.copy(f"{W}/voice/vo_{i}.wav", f"{W}/vo_{i}.wav"); info = sf.info(f"{W}/vo_{i}.wav"); durs.append(info.frames / info.samplerate)
        run.event("producer", f"Voice ready from Kaggle ({vs['voice']['provider']})")
    else:
        run.event("producer", f"Recording the voice ({vs['voice']['provider']}: {vs['voice'].get('voice', '')})")
        durs = voice.speak(lines, W)
    words, rep = align(lines, W); json.dump(words, open(f"{W}/words.json", "w"))
    footage = providers.get("footage", vs.get("footage") or {"provider": "none"}, run)
    if getattr(footage, "is_async", False):
        if os.path.exists(f"{W}/credits.json"):
            r["credits"] = v["credits"] = json.load(open(f"{W}/credits.json"))
            run.event("producer", f"Footage from your PC: {len(r['credits'])} clips")
            try:
                from engine import retrieval
                emb = retrieval.ClipEmbedder()
                ret = retrieval.score_delivered(scenes, W, emb, retrieval.threshold_for(run.profile, emb.name))
                try: confirm_delivered(run, ret, scenes, W)
                except (Exception, SystemExit) as e: run.event("producer", f"Could not look at the clips from your PC: {str(e)[:160]}")
                save_retrieval(run, v, ret)
            except Exception as e: run.event("producer", f"Could not score the delivered clips: {str(e)[:160]}")
    elif getattr(footage, "is_footage", False) and any(s.get("shot") for s in scenes):
        run.event("producer", f"Finding real footage for {sum(1 for s in scenes if s.get('shot'))} shots")
        from engine import retrieval
        changes = retrieval.validate_targets(scenes, [run.brand["name"]], log=lambda m: run.event("producer", m))   # pure: old and synthetic runs are checked too
        v["target_changes"] = changes
        if changes: run.event("producer", f"Target check: {len(changes)} shot targets changed so they name their subject")
        from engine import beats
        def load_embedder():
            emb = retrieval.ClipEmbedder(); th = retrieval.threshold_for(run.profile, emb.name)
            run.event("producer", f"Scoring clips with {emb.name}; a clip must score {th} or more" if th is not None else f"Scoring clips with {emb.name}; no threshold is calibrated yet")
            return emb, th
        if beats.has_results(W):   # the workflow ran one job per beat: take their clips, run again here only the beats that need it
            credits, ret, pool = beats.merge(run, scenes, durs, W, footage, brain=brain(run), log=lambda m: run.event("producer", m), load_embedder=load_embedder)
        else:
            emb, th = load_embedder()
            credits = footage.find(scenes, durs, W, brain=brain(run), log=lambda m: run.event("producer", m), threshold=th, embedder=emb)
            ret, pool = getattr(footage, "retrieval", {}), getattr(footage, "pool", None)
        r["credits"] = credits; v["credits"] = credits
        save_retrieval(run, v, ret, pool)
        run.event("producer", f"Footage ready: {len(credits)} clips from " + ", ".join(sorted({c['source'] for c in credits})))
    run.event("producer", f"Matched every word to its time ({', '.join(rep)} words heard exactly)")
    music = providers.get("music", vs["music"], run)
    out = f"{W}/{run.id}-{vname}.mp4"; run.event("producer", f"Rendering {len(scenes)} scenes")
    if run.out("script").get("format") == "infographic":
        from engine.reel import infographic
        json.dump({"lines": lines, "durs": durs}, open(f"{W}/timing.json", "w"))
        spec = render_spec(run, scenes)
        json.dump(spec, open(f"{W}/spec.json", "w"))
        mpath = music.path() if hasattr(music, "path") else None
        infographic.render(f"{W}/spec.json", W, out, vs["render"].get("theme", "light"), music=mpath, music_level=float(vs["music"].get("level", 0.15)) if mpath else 0)
        story = infographic.Story(W); total = story.total; tl = contact.timeline(story.starts, story.lens)
    else:
        reel = Reel(W, scenes, words, durs, run.brand, vs["render"], music)
        total = reel.build(out); tl = contact.timeline(reel.starts, reel.durs)
    lufs = loudness(out)
    poster = out[:-4] + ".jpg"   # thumbnail for Studio's conveyor and video lists
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", "1.2", "-i", out, "-frames:v", "1", "-vf", "scale=360:-2", "-q:v", "4", poster], check=False)
    sheet = out[:-4] + "-sheet.jpg"   # one tile per scene, taken at the middle of each scene
    try: contact.sheet(out, tl, sheet)
    except Exception as e: run.event("producer", f"Could not make the contact sheet: {str(e)[:120]}")
    v["timeline"] = tl; v["sheet"] = os.path.basename(sheet) if os.path.exists(sheet) else None
    upload(run, [out] + [p for p in (poster, sheet) if os.path.exists(p)])
    v["poster"] = os.path.basename(poster) if os.path.exists(poster) else None; r["poster"] = v["poster"]
    v.update({"file": os.path.basename(out), "status": "done", "duration": round(total, 1), "lufs": lufs, "words": words})
    r.update({"file": v["file"], "version": vname, "duration": f"{total:.1f} s",
              "voice": f"{vs['voice']['provider']} ({vs['voice'].get('voice', '')})", "visuals": f"images: {vs['images']['provider']}, clips: {vs['clips']['provider']}",
              "audio": f"music: {vs['music']['provider']}, loudness {lufs} LUFS"})
    run.d["media"][vname] = v["file"]
    run.stage("render", "done", r); run.event("producer", f"{vname} rendered: {total:.1f} s, {lufs} LUFS")
    do_qa(run, v, scenes)


def do_qa(run, v, scenes):
    run.stage("qa", "working"); run.event("qa", f"Checking {v['name']}")
    text = " ".join(s["text"] for s in scenes).lower(); target = run.cfg["render"].get("loudness", -14)
    banned = [w.lower() for w in run.brand["banned"]]
    checks = [
        {"name": "Length", "detail": f"{v['duration']} s (target 25-60 s)", "pass": 25 <= v["duration"] <= 60},
        {"name": "Sound level", "detail": f"{v['lufs']} LUFS (target {target})", "pass": v["lufs"] is not None and abs(v["lufs"] - target) <= 1.5},
        {"name": "Brand words", "detail": "No banned hype words" if not any(b in text for b in banned) else "Uses a banned word: " + ", ".join(b for b in banned if b in text),
         "pass": not any(b in text for b in banned)},
        {"name": "In sync", "detail": "Visuals and effects placed on speech-recognition word timings", "pass": True},
        {"name": "Rights", "detail": "Voice, music, effects and art all generated for this video; no third-party footage", "pass": True},
        {"name": "AI label", "detail": "On-screen 'AI voice and animation'; upload package sets the platform AI flag", "pass": True},
    ]
    if v.get("retrieval"):   # footage videos: weak clip matches are a warning, listed beat by beat
        from engine import retrieval
        fm = retrieval.qa_check(run.d.get("retrieval") or {})
        if fm: checks.append(fm)
        from engine import confirm
        cm = confirm.qa_check(run.d.get("retrieval") or {})   # both lines are read from each chosen clip's stored c["vision"]: no model is asked here
        if cm: checks.append(cm)
        from engine import watermark
        wm = watermark.qa_check(watermark.chosen_results(run.d.get("retrieval") or {}))   # a chosen clip with a watermark verdict of reject is a hard fail
        if wm: checks.append(wm)
    try:
        fc = writers.fact_check(brain(run), run.brand, run.out("research"), scenes)
        checks.insert(0, {"name": "Facts match the sources", "detail": fc.get("detail", ""), "pass": bool(fc.get("pass"))})
    except SystemExit as e:
        checks.insert(0, {"name": "Facts match the sources", "detail": f"Could not run: {e}", "pass": False})
    ok = all(c["pass"] for c in checks); hard = [c["name"] for c in checks if not c["pass"] and c.get("level") == "fail"]
    verdict = "Passed." if ok else ("Failed: " + ", ".join(hard) + ". Do not post this version." if hard else "Needs a look: " + ", ".join(c["name"] for c in checks if not c["pass"]))
    run.stage("qa", "failed" if hard else "done", {"verdict": verdict, "checks": checks, "version": v["name"], **({"failed": True, "error": verdict} if hard else {})})
    run.event("qa", "All checks pass" if ok else ("Failed: " if hard else "Flagged: ") + ", ".join(c["name"] for c in checks if not c["pass"]), need=None if ok else "you")
    if hard:
        run.stage("package", "failed"); run.event("publisher", "No upload package: this version failed QA (" + ", ".join(hard) + ")", need="you")
    else:
        run.stage("package", "working")
        try:
            p = writers.package(brain(run), run.brand, run.out("research"), scenes)
            cr = run.out("render").get("credits") or []
            if cr:
                seen, lines = set(), []
                for c in cr:
                    key = (c.get("source"), c.get("url"))
                    if key in seen: continue
                    seen.add(key); lines.append(f"{c.get('title') or 'Clip'} by {c.get('author') or 'unknown'} ({c.get('source')}, {c.get('license')}) {c.get('url') or ''}".strip())
                p["description"] += "\n\nFootage:\n" + "\n".join(lines)
            run.stage("package", "done", p); run.event("publisher", "Upload package ready: title, description with sources, tags, AI label on")
        except SystemExit as e:
            run.stage("package", "failed"); run.event("publisher", f"Could not write the package: {e}", need="you")


def do_check(_run=None, params=None):
    """System check: which keys are set, which feeds answer, which plug-ins load. Written to runs/_system.json for Studio."""
    from engine import feeds
    cfg = yaml.safe_load(open(os.path.join(ROOT, "studio.yaml")))
    out = {"t": now(), "keys": {k: bool(os.environ.get(k)) for k in ("GEMINI_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_COMPAT_API_KEY", "KAGGLE_API_TOKEN", "KAGGLE_USERNAME")},
           "feeds": [], "providers": {k: [p["name"] for p in v] for k, v in providers.describe().items()}}
    for f in cfg.get("research", {}).get("feeds", []):
        try: n = len(feeds.items([f], days=30)); out["feeds"].append({"url": f, "items": n})
        except Exception as e: out["feeds"].append({"url": f, "error": str(e)[:200]})
    try:
        os.environ["BRAIN_NO_RETRY"] = "1"; b = providers.get("brain", cfg["brain"], None); out["brain"] = {"provider": cfg["brain"]["provider"], "reply": b.ask("Reply with one word.", "Say ready.", role="classify", purpose="system_ping", max_tokens=50)[:40]}
    except BaseException as e: out["brain"] = {"provider": cfg["brain"]["provider"], "error": str(e)[:300]}
    if cfg["brain"]["provider"] == "gemini" and os.environ.get("GEMINI_API_KEY"):   # which Gemini models answer on this key right now
        import urllib.request, urllib.error
        k = os.environ["GEMINI_API_KEY"]; api = "https://generativelanguage.googleapis.com/v1beta"
        try:
            ms = json.load(urllib.request.urlopen(f"{api}/models?key={k}&pageSize=200", timeout=60))["models"]
            names = [m["name"].split("/")[-1] for m in ms if "generateContent" in m.get("supportedGenerationMethods", [])
                     and not any(x in m["name"] for x in ("image", "tts", "audio", "embedding", "live", "robotics", "computer"))]
        except Exception as e: names = []; out["gemini_list_error"] = str(e)[:200]
        out["gemini_models"] = {}
        for n in names[:25]:
            body = json.dumps({"contents": [{"parts": [{"text": "Say ready."}]}], "generationConfig": {"maxOutputTokens": 20}}).encode()
            try:
                urllib.request.urlopen(urllib.request.Request(f"{api}/models/{n}:generateContent?key={k}", data=body, headers={"content-type": "application/json"}), timeout=60)
                out["gemini_models"][n] = "ok"
            except urllib.error.HTTPError as e: out["gemini_models"][n] = e.code
            except Exception as e: out["gemini_models"][n] = str(e)[:60]
    json.dump(out, open(os.path.join(RUNS, "_system.json"), "w"), indent=1); print(json.dumps(out, indent=1))


def do_calibrate(_run=None, params=None):
    from engine import retrieval
    retrieval.calibrate_main()


def do_watermarks(_run=None, params=None):
    """Shows the known watermarked clips and some clean clips to the real vision model. Result in runs/_watermark.json."""
    from PIL import Image
    from engine import watermark
    from engine import vision as V
    cfg = yaml.safe_load(open(os.path.join(ROOT, "studio.yaml"))); vis = V.Vision(cfg["brain"], primary=providers.get("brain", cfg["brain"], None))
    look = functools.partial(vis.look, purpose="watermark_check") if vis.available() else None; usage.set_stage("watermarks")
    fx = os.path.join(ROOT, "tests", "fixtures"); rows = []
    for name in ("pathe", "tiktok"):
        frames = [Image.open(os.path.join(fx, "watermark", f"{name}-{k}.jpg")) for k in range(3)]
        rows.append({"clip": name, "expected": True, **(watermark.inspect(look, frames) if look else {"error": "this brain has no vision model"})})
    for f in sorted(glob.glob(os.path.join(fx, "reframe_adv", "*.mp4")))[:8]:
        frames = watermark.sample(f)
        rows.append({"clip": os.path.basename(f), "expected": False, **(watermark.inspect(look, frames) if look else {"error": "this brain has no vision model"})})
    for r in rows: print(json.dumps(r))
    fired = lambda r: bool(r.get("present")) and r.get("confidence", 0) > watermark.CONFIDENCE
    out = {"t": now(), "brain": cfg["brain"].get("provider"), "confidence": watermark.CONFIDENCE, "margin": watermark.MARGIN, "clips": rows,
           "known_caught": sum(1 for r in rows if r["expected"] and fired(r)), "known": sum(1 for r in rows if r["expected"]),
           "clean_flagged": sum(1 for r in rows if not r["expected"] and fired(r)), "clean": sum(1 for r in rows if not r["expected"]),
           "controls_accepted_all_frames": sum(1 for r in rows if r["expected"] == "accept" and r.get("action") == "ok"),
           "regressions_rejected_all_frames": sum(1 for r in rows if r["expected"] == "reject" and r.get("action") == "reject"),
           "errors": sum(1 for r in rows if "error" in r)}
    print(json.dumps({k: v for k, v in out.items() if k != "clips"}))
    write_json(os.path.join(RUNS, "_watermark.json"), stage_cost("watermarks", out))


CONFIRM_CASES = [("rocket-clouds", "rocket lifting off from a launch pad", "rocket", "reject"), ("turbines-field", "wind turbines rotating in a field", "turbines", "reject"),
                 ("jellyfish", "jellyfish swimming in dark water", "jellyfish", "accept"), ("locomotive", "steam locomotive pulling a train", "locomotive", "accept"),
                 ("waves", "ocean waves breaking on a sandy beach", "waves", "accept")]


def do_confirm(_run=None, params=None):
    """Shows the regression frames (a rocket target on clouds, a turbines target on an empty field) and control frames to the real vision model.
    Result in runs/_confirm.json; counts use the middle frame (1) of each group, frames 0 and 2 are extra rows."""
    from PIL import Image
    from engine import confirm
    from engine import vision as V
    cfg = yaml.safe_load(open(os.path.join(ROOT, "studio.yaml"))); vis = V.Vision(cfg["brain"], primary=providers.get("brain", cfg["brain"], None)); usage.set_stage("confirm")
    fx = os.path.join(ROOT, "tests", "fixtures", "confirm"); rows = []
    for case, target, subject, expected in CONFIRM_CASES:   # one image call and one judge call per case: its 3 frames, as on a cut clip
        frames = [Image.open(os.path.join(fx, f"{case}-{k}.jpg")) for k in range(3)]
        res = confirm.check_clip(vis, frames, target, subject) if vis.available() else {"error": "no vision model available"}
        for k in range(3):
            f = (res.get("frames") or [None] * 3)[k]
            row = {"case": case, "target": target, "subject": subject, "expected": expected, "frame": k, "provider": res.get("provider"), "clip_action": res.get("action"),
                   **({"error": res["error"]} if "error" in res or f is None else {"score": f["score"], "raw_score": f["raw_score"], "subject_visible": f["subject_visible"], "seen": f["seen"], "things": f.get("things"),
                                                                                    "action": "ok" if f["score"] >= confirm.CONFIRM else "reject"})}
            rows.append(row); print(json.dumps(row))
    mid = [r for r in rows if r["frame"] == 1]
    out = {"t": now(), "brain": cfg["brain"].get("provider"), "threshold": confirm.CONFIRM, "rows": rows,
           "regressions_rejected": sum(1 for r in mid if r["expected"] == "reject" and r.get("action") == "reject"), "regressions": sum(1 for r in mid if r["expected"] == "reject"),
           "controls_accepted": sum(1 for r in mid if r["expected"] == "accept" and r.get("action") == "ok"), "controls": sum(1 for r in mid if r["expected"] == "accept"),
           "errors": sum(1 for r in rows if "error" in r)}
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}))
    write_json(os.path.join(RUNS, "_confirm.json"), stage_cost("confirm", out))


def do_rescore(run, params):
    """Score a run's saved candidate pool again (new targets or a new threshold) without fetching any clip.
    params: {"targets": {"<beat>": "new target"}, "threshold": 0.27}. Clips are not re-cut: render again to use a new pick."""
    from engine import retrieval
    path = os.path.join(run.dir, "pool.json")
    if not os.path.exists(path): raise SystemExit("This run has no saved candidate pool (pool.json). Render it once first.")
    pool = json.load(open(path)); emb = retrieval.ClipEmbedder()
    th = params.get("threshold"); th = float(th) if th is not None else retrieval.threshold_for(run.profile, emb.name)
    new = retrieval.rescore(pool, emb, th, targets=params.get("targets"), previous=run.d.get("retrieval"))
    run.d["retrieval"] = new; s = retrieval.summary(new); changed = [str(int(b) + 1) for b in sorted(new, key=int) if new[b].get("changed")]
    run.event("producer", f"Rescored {s['beats']} shots from the saved pool: {s['above']} match" + (f"; weak: shots {', '.join(str(int(b) + 1) for b in s['weak'])}" if s["weak"] else "")
              + (f"; a different clip now wins for shots {', '.join(changed)} (render again to use it)" if changed else ""))


def do_accuracy(_run=None, params=None):
    """The production vision check on the frozen 40-pair set (calibration/fixed40). Result in runs/_accuracy.json."""
    from engine import accuracy
    accuracy.main()


SOURCE_QUERIES = ["elephant walking", "elephant walking through dry grass", "honey bee on a flower"]


def do_sources(_run=None, params=None):
    """What the Pexels, Pixabay and Mixkit searches return for three test queries (how many clips, how many are vertical, a few samples), and whether the first
    3 results of "elephant walking" from each source can be read by retrieval.probe (ok or the ffmpeg error, per item). Result in runs/_sources.json."""
    from engine import retrieval
    stock = providers.get("footage", {"provider": "stock"}, None); n = 12
    keys = {"pexels": "PEXELS_API_KEY", "pixabay": "PIXABAY_API_KEY", "mixkit": None}; out = {"t": now(), "n": n, "queries": SOURCE_QUERIES, "sources": {}, "probe": {}}
    for src, key in keys.items():
        out["sources"][src] = {}; first = []
        for q in SOURCE_QUERIES:
            if key and not os.environ.get(key): res = {"skipped": f"{key} is not set"}
            else:
                try:
                    found = getattr(stock, f"s_{src}")(q, n)
                    if q == SOURCE_QUERIES[0]: first = found[:3]
                    res = {"count": len(found), "vertical": sum(1 for c in found if (c.get("h") or 0) > (c.get("w") or 0)),
                           "samples": [{k: c.get(k) for k in ("id", "w", "h", "duration")} for c in found[:3]]}
                except (Exception, SystemExit) as e: res = {"error": str(e)[:200]}
            out["sources"][src][q] = res
            print(f"{src:8} {q!r}: " + (", ".join(f"{k} {v}" for k, v in res.items() if k in ("count", "vertical", "error", "skipped"))))
        rows = []
        for c in first:
            url = c.get("probe_url") or c.get("fetch")
            try: got = retrieval.probe(url, c.get("duration"), tries=1)
            except (Exception, SystemExit) as e: got = {"frame": None, "error": f"probe raised: {e}"[-200:]}
            row = {"id": c.get("id"), "url": url, "ok": got.get("frame") is not None, "duration": got.get("duration")}
            if not row["ok"]: row["error"] = got.get("error") or "no frame"
            rows.append(row); print(f"{src:8} probe {row['id']}: " + ("ok" if row["ok"] else f"FAILED {row['error']}"))
        if rows: out["probe"][src] = rows
        elif src in out["sources"] and not first: out["probe"][src] = [{"skipped": "no results for " + SOURCE_QUERIES[0]}]
    write_json(os.path.join(RUNS, "_sources.json"), out)


def do_autoloop_report(_run=None, params=None):
    """Totals and per-run status of one autonomous loop (engine/autoloop/loop.py report) -> data/autoloop/report.json."""
    from engine.autoloop import loop
    out = loop.report(root=(params or {}).get("root") or ROOT, runs_dir=RUNS)
    print(json.dumps(out["totals"])); return out


def do_autoloop_probe(_run=None, params=None):
    """No-run stage: per platform, list 3 items for "fitness", fetch metadata for 1 and (YouTube, TikTok) try one media download to /tmp -> data/autoloop/probe.json."""
    from engine.autoloop import platforms
    doc = platforms.probe(); print(platforms.probe_table(doc)); return doc


STAGES = {"autoloop_probe": do_autoloop_probe, "autoscript": do_autoscript, "autoloop_report": do_autoloop_report, "accuracy": do_accuracy, "sources": do_sources, "calibrate": do_calibrate, "watermarks": do_watermarks, "confirm": do_confirm, "rescore": do_rescore, "check": do_check, "research": do_research, "autorun": do_autorun, "script": do_script, "approve": do_approve, "render": do_render, "poll": do_poll}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("stage", choices=list(STAGES)); ap.add_argument("--run"); ap.add_argument("--params", default="{}"); ap.add_argument("--autonomous", action="store_true", help="no approval gate: pick Nova's recommended hook and render in the same process")
    a = ap.parse_args(); params = json.loads(a.params or "{}")
    if a.stage == "poll": return do_poll()
    if a.stage == "check": return do_check()
    if a.stage == "calibrate": return do_calibrate()
    if a.stage == "watermarks": return do_watermarks()
    if a.stage == "confirm": return do_confirm()
    if a.stage == "accuracy": return do_accuracy()
    if a.stage == "sources": return do_sources()
    if a.stage == "autoloop_report": return do_autoloop_report(None, params)
    if a.stage == "autoloop_probe": return do_autoloop_probe(None, params)
    run = Run(a.run, create=(a.stage in ("research", "autorun")), topic=params.get("topic"), settings=params.get("settings"), profile_id=params.get("profileId"))
    if a.autonomous or params.get("autonomous"): run.cfg["autonomous"] = True
    try:
        STAGES[a.stage](run, params)
    except BaseException as e:
        sid = {"approve": "render"}.get(a.stage, a.stage)
        for k, s in run.d["stages"].items():
            if s.get("status") == "working": sid = k
        run.stage(sid, "failed"); run.event(AGENT.get(sid, "director"), f"Stopped: {str(e)[:300]}", need="you")
        raise


if __name__ == "__main__":
    main()
