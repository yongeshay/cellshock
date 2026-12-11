"""One beat of a footage video, on its own. The stage workflow (.github/workflows/stage.yml) runs one job per beat in parallel and the stage job puts the results together,
so a footage video renders in the time of its slowest beat instead of the sum of ten.

  python -m engine.beats plan --run run-004                 # prints the beat numbers to fan out over, as JSON ([] when the run is not a stock-footage run). Needs only pyyaml.
  python -m engine.beats run  --run run-004 --beat 3 --params '{}'
                                                            # search, probe, CLIP gate, cut, vision check for beat 3 -> work/run-004/beats/03/
                                                            #   clip.mp4 (absent when no clip was found), record.json (the beat's retrieval record), pool.json (its candidate pool),
                                                            #   credit.json (the clip's credit, or null), log.json (the log lines)
  STAGE (env, or --stage) is the stage the workflow was started for (approve | render): an approval's edits are applied to the scenes first, as the stage will.

A beat job runs before any voice exists, so its clip is cut to the estimated spoken length (words / 2.6 s) + 1.5 s, at least 3.5 s; the reel loops a short clip.
The motion floor is computed from the beat's own candidate pool. merge() (used by pipeline.finish_render) takes the results back: a beat that failed or left nothing
behind is run again in-process, and when two beats chose the same clip the better-scoring beat keeps it and the other is run again without it."""
import argparse, json, os, shutil, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORDS_PER_SECOND, TAIL, MIN_CUT, REEL_PAD = 2.6, 1.5, 3.5, 0.6   # REEL_PAD: stock.find cuts durs[beat] + 0.6 s
BUDGET, REDO_BUDGET = 420, 240   # seconds per beat: BEAT_BUDGET (env) for engine.beats run, and for an in-process re-run at assembly
FILES = ("clip.mp4", "record.json", "pool.json", "credit.json", "log.json")   # a beat job also leaves usage.jsonl: its model calls (engine/usage.py); take_usage() / merge() add them to the run's cost


def est_cut(text):
    """How long the beat's clip is cut when no voice exists yet: spoken seconds + 1.5, at least 3.5."""
    return max(MIN_CUT, len(str(text or "").split()) / WORDS_PER_SECOND + TAIL)


def est_spoken(text):
    """The voice length expected for a beat before any voice exists: words / 2.6 + 0.35 s. The reel shows the clip for this long (from its first frame)."""
    return len(str(text or "").split()) / WORDS_PER_SECOND + 0.35


def beat_dir(work, n): return os.path.join(work, "beats", f"{n:02d}")


def has_beat(scene): return bool(scene.get("target") or (scene.get("shot") or {}).get("query"))


# ---------------------------------------------------------------- what a run's beats are
def scenes_for(run, stage, params):
    """The scenes the render will use. For `approve`, the approval's hook and edits are applied first (in memory only; nothing is saved)."""
    from engine import pipeline
    sc = run.out("script")
    if stage != "approve": return pipeline.scenes_of(run)
    had = "final" in sc; before = sc.get("final"); sc["final"] = pipeline.approved_scenes(sc, params or {})
    try: return pipeline.scenes_of(run)
    finally:
        if had: sc["final"] = before
        else: sc.pop("final", None)


def settings_for(run, stage, params):
    from engine import pipeline
    return pipeline.deep_merge(run.cfg, (params or {}).get("settings") or {}) if stage == "render" else run.cfg


def plan(run_id, stage, params):
    """Beat numbers to fan out over: [] unless the stage is approve/render of a run whose footage provider is stock and whose scenes have shots."""
    if stage not in ("approve", "render") or not run_id or (stage == "approve" and (params or {}).get("park")): return []
    from engine import pipeline
    if not os.path.exists(os.path.join(pipeline.RUNS, run_id, "run.json")): return []
    run = pipeline.Run(run_id)
    if (settings_for(run, stage, params).get("footage") or {}).get("provider") != "stock": return []
    scenes = scenes_for(run, stage, params)
    if not any(s.get("shot") for s in scenes): return []
    return [i for i, s in enumerate(scenes) if has_beat(s)]


# ---------------------------------------------------------------- one beat
def run_beat(footage, scenes, n, folder, dur, brain=None, log=print, threshold=None, embedder=None, vision=None, exclude=(), budget=None, start=None, shown=None):
    """The per-beat routine, exactly what stock.find does for one beat: search, probe, CLIP gate, cut, vision check, cap of 3, synonym retry.
    budget (seconds, counted from `start`, default now): when spent, no new candidate is gathered; the best already scored are still cut and checked (retrieval.match deadline).
    dur is what stock.find adds 0.6 s to for the cut. shown: the seconds the reel will show of the clip (the real voice length when known); without it the expected
    spoken length est_spoken(text) is used, and the vision check samples frames at 10/50/90% of the first min(cut, shown) seconds of the cut. Returns {"record", "pool", "credit", "log", "clip"}; the cut is folder/clips/NN.mp4 (clip is its path or None)."""
    deadline = None if budget is None else (start if start is not None else time.monotonic()) + float(budget)
    lines = []
    def say(m): lines.append(m); log(m)
    os.makedirs(folder, exist_ok=True)
    durs = [dur] * len(scenes)
    try: footage.shown = {n: float(shown) if shown is not None else est_spoken(scenes[n].get("text"))}
    except AttributeError: pass
    credits = footage.find(scenes, durs, folder, brain=brain, log=say, threshold=threshold, embedder=embedder, vision=vision, only=[n], exclude=exclude, deadline=deadline)
    rec = (getattr(footage, "retrieval", None) or {}).get(str(n))
    pool = (getattr(footage, "pool", None) or {}).get("beats", {}).get(str(n))
    clip = os.path.join(folder, "clips", f"{n:02d}.mp4")
    return {"record": rec, "pool": {"model": (footage.pool or {}).get("model") if getattr(footage, "pool", None) else None, "beats": {str(n): pool}} if pool else None,
            "credit": credits[0] if credits else None, "log": lines, "clip": clip if (credits and os.path.exists(clip)) else None}


def write_beat(out, res):
    """res as run_beat returns it -> the files in `out` (record.json last: a folder with it is complete)."""
    from engine.pipeline import write_json
    shutil.rmtree(out, ignore_errors=True); os.makedirs(out)
    if res["clip"]: shutil.copy(res["clip"], os.path.join(out, "clip.mp4"))
    write_json(os.path.join(out, "pool.json"), res["pool"]); write_json(os.path.join(out, "credit.json"), res["credit"]); write_json(os.path.join(out, "log.json"), res["log"])
    write_json(os.path.join(out, "record.json"), res["record"])


def beat_budget():
    try: return float(os.environ.get("BEAT_BUDGET") or BUDGET)
    except ValueError: return float(BUDGET)


def cmd_run(run_id, n, stage, params):
    t0 = time.monotonic()
    from engine import pipeline, providers, retrieval, usage
    run = pipeline.Run(run_id); run.track_usage = False; usage.set_stage("footage")   # this process's model calls go to the beat folder, not to the run
    scenes = scenes_for(run, stage, params)
    if not (0 <= n < len(scenes)) or not has_beat(scenes[n]): raise SystemExit(f"Beat {n} of {run_id} has nothing to search for")
    retrieval.validate_targets(scenes, [run.brand["name"]], log=print)     # as the render does, so the target and subject are the ones it will see
    vcfg = settings_for(run, stage, params)
    footage = providers.get("footage", vcfg.get("footage") or {"provider": "none"}, run)
    if not getattr(footage, "is_footage", False): raise SystemExit("This run's footage provider is not a stock-footage provider")
    emb = retrieval.ClipEmbedder(); th = retrieval.threshold_for(run.profile, emb.name)
    print(f"Beat {n + 1}: \"{scenes[n]['target']}\"; scoring with {emb.name}, a clip must score {th} or more" if th is not None else f"Beat {n + 1}: scoring with {emb.name}; no threshold is calibrated yet", flush=True)
    work = os.path.join(pipeline.WORK, run_id); folder = os.path.join(work, "beats", f"_work-{n:02d}")
    shutil.rmtree(folder, ignore_errors=True)
    try:
        res = run_beat(footage, scenes, n, folder, est_cut(scenes[n]["text"]) - REEL_PAD, brain=pipeline.brain(run), log=lambda m: print(m, flush=True), threshold=th, embedder=emb,
                       budget=beat_budget(), start=t0)
        if not res["record"]: raise SystemExit(f"Beat {n}: nothing was recorded")
        write_beat(beat_dir(work, n), res); shutil.rmtree(folder, ignore_errors=True)
    finally:
        usage.append_jsonl(os.path.join(beat_dir(work, n), "usage.jsonl"), usage.drain())   # after write_beat (it clears the folder); also kept when the beat failed
    r = res["record"]; print(f"Beat {n + 1}: " + (f"chose {r['chosen']} (score {r['score']})" if r["chosen"] else f"no footage ({r.get('weak_reason')})"), flush=True)


# ---------------------------------------------------------------- putting the beats back together
def _dir_of(work, n):
    """Where the results of beat n are: beats/NN (a local run) or beats/beat-NN (one folder per downloaded artifact)."""
    for name in (f"{n:02d}", f"beat-{n:02d}"):
        d = os.path.join(work, "beats", name)
        if os.path.exists(os.path.join(d, "record.json")): return d
    return None


def has_results(work):
    return os.path.isdir(os.path.join(work, "beats")) and any(_dir_of(work, n) for n in range(100))


def _load(work, n, target):
    """The stored result of beat n, or None when it is missing, unreadable, incomplete, or was made for a different target."""
    d = _dir_of(work, n)
    if not d: return None
    try:
        rec = json.load(open(os.path.join(d, "record.json")))
        if rec.get("target") != target: return None
        clip = os.path.join(d, "clip.mp4")
        if rec.get("chosen") and not os.path.exists(clip): return None
        def j(name, default=None):
            try: return json.load(open(os.path.join(d, name)))
            except (OSError, ValueError): return default
        return {"record": rec, "pool": j("pool.json"), "credit": j("credit.json"), "log": j("log.json", []), "clip": clip if rec.get("chosen") else None}
    except (OSError, ValueError): return None


def take_usage(work):
    """The model calls the beat jobs made (beats/*/usage.jsonl) go into the usage buffer, so the run's save adds them to usage.jsonl and run.d["cost"]. Each file is taken once
    (renamed usage.merged.jsonl), also for a beat that is run again below; returns the number of calls taken."""
    from engine import usage
    root = os.path.join(work, "beats"); n = 0
    for name in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        f = os.path.join(root, name, "usage.jsonl")
        if name.startswith("_") or not os.path.exists(f): continue
        calls = usage.read_jsonl(f); usage.add(calls); n += len(calls)
        try: os.replace(f, os.path.join(root, name, "usage.merged.jsonl"))
        except OSError: pass
    return n


SPAN_TOLERANCE = 0.3   # seconds: a scene this much longer or shorter than the span the job checked is checked again on the span it really shows


def recheck(r, L, scene, brain, vision, log, n):
    """The chosen clip of a beat job's result r was checked over c["vision"]["span"] = [start, end]. When the scene's real length L differs from that span by more than
    SPAN_TOLERANCE, check it again on 3 frames of [shown_start, shown_start + L] (one image call and one judge call, confirm.check_clip) and store the answer on the
    candidate as vision_shown. Returns that check, or None when none was needed or none could be made."""
    rec = r["record"]; c = next((x for x in rec.get("candidates", []) if x.get("id") == rec.get("chosen")), None)
    v = (c or {}).get("vision") or {}; span = v.get("span")
    if not c or not r.get("clip") or not span or v.get("unchecked") or "error" in v: return None
    if round(abs(L - (span[1] - span[0])), 3) <= SPAN_TOLERANCE: return None
    from engine import confirm, retrieval, vision as V, watermark
    vis = vision or V.Vision(getattr(brain, "cfg", None), primary=brain)
    if not vis.available(): return None
    shown_start = float(span[0])   # the reel plays the cut from its start; the check had the same start
    res = confirm.check_clip(vis, watermark.sample(r["clip"], start=shown_start, span=L), rec.get("target") or scene.get("target"), scene.get("subject") or retrieval._subject_from_query(scene))
    res["span"] = [shown_start, round(shown_start + L, 2)]; c["vision_shown"] = res
    log(f"Shot {n + 1}: the scene shows {L:.1f} s of the clip, the job checked {span[1] - span[0]:.1f} s; checked again on the shown part: "
        + ("rejected (" + str(res.get("reason") or "not confirmed after cut") + ")" if res.get("action") == "reject" else "kept"))
    return res


def merge(run, scenes, durs, work, footage, brain=None, log=print, load_embedder=None, vision=None):
    """Takes the beat jobs' results from work/beats/ and returns (credits, retrieval, pool); the clips are put in work/clips/NN.mp4.
    A beat with no stored result (its job failed) is run again here; when several beats chose the same clip the one with the best CLIP score keeps it (the lower
    beat number on a tie) and each other is run again here without any clip another beat holds. load_embedder() -> (embedder, threshold) is only called when a beat has to be run again."""
    take_usage(work)
    todo = [i for i, s in enumerate(scenes) if has_beat(s)]
    got = {n: _load(work, n, scenes[n].get("target")) for n in todo}
    missing = [n for n in todo if got[n] is None]
    by_clip = {}
    for n in todo:
        if got[n] and got[n]["record"].get("chosen"): by_clip.setdefault(got[n]["record"]["chosen"], []).append(n)
    dup = {}
    for cid, ns in by_clip.items():
        if len(ns) > 1:
            keep = max(ns, key=lambda n: (got[n]["record"].get("score") or 0, -n))
            for n in ns:
                if n != keep: dup[n] = (cid, keep)
    for n in todo:
        if got[n]:
            for m in got[n]["log"] or []: log(m)
    log(f"Footage from {len(todo) - len(missing)} beat jobs" + (f"; no result from the job for shot {', '.join(str(n + 1) for n in missing)}" if missing else ""))
    rejected, rejected_vs = {}, {}
    for n in todo:                      # the job checked the clip over its expected span; the voice may have made the scene a different length
        if got[n] and n not in dup and n not in missing:
            vs = recheck(got[n], durs[n], scenes[n], brain, vision, log, n)
            if vs and vs.get("action") == "reject": rejected[n] = (got[n]["record"]["chosen"],); rejected_vs[n] = vs
    redo = sorted(set(missing) | set(dup) | set(rejected))
    for n in dup: got[n] = None
    for n in missing: got[n] = None
    for n in rejected: got[n] = None
    for n in redo:
        why = f"its job left no result" if n in missing else (f"its clip {dup[n][0]} went to the better match in shot {dup[n][1] + 1}" if n in dup else f"the part of clip {rejected[n][0]} the voice shows did not pass the check")
        log(f"Shot {n + 1}: running it again here ({why})")
        emb, th = load_embedder() if load_embedder else (None, None)
        held = {got[m]["record"]["chosen"] for m in todo if got[m] and got[m]["record"].get("chosen")}
        folder = os.path.join(work, "beats", f"_redo-{n:02d}"); shutil.rmtree(folder, ignore_errors=True)
        res = run_beat(footage, scenes, n, folder, durs[n], brain=brain, log=log, threshold=th, embedder=emb, vision=vision, exclude=held | set(rejected.get(n, ())), budget=REDO_BUDGET, shown=durs[n])
        if not res["record"]: raise SystemExit(f"Shot {n + 1}: the second try recorded nothing")
        if n in rejected_vs: res["record"].setdefault("assembly_rejects", []).append({"id": rejected[n][0], "vision_shown": rejected_vs[n]})
        got[n] = res
    os.makedirs(os.path.join(work, "clips"), exist_ok=True)
    credits, retrieval_out, beats, model = [], {}, {}, None
    for n in todo:
        r = got[n]; dest = os.path.join(work, "clips", f"{n:02d}.mp4")
        if r["clip"]: shutil.copy(r["clip"], dest)
        elif os.path.exists(dest): os.remove(dest)
        retrieval_out[str(n)] = r["record"]
        if r["pool"]: beats.update(r["pool"]["beats"]); model = model or r["pool"].get("model")
        if r["record"].get("chosen") and r["credit"]: credits.append(r["credit"])
    for d in (os.path.join(work, "beats", x) for x in os.listdir(os.path.join(work, "beats"))):
        if os.path.basename(d).startswith(("_work-", "_redo-")): shutil.rmtree(d, ignore_errors=True)
    return credits, retrieval_out, {"model": model or (retrieval_out and next(iter(retrieval_out.values())).get("model")), "beats": beats}


# ---------------------------------------------------------------- command line
def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["plan", "run"]); ap.add_argument("--run", default=os.environ.get("RUN_ID", ""))
    ap.add_argument("--beat", type=int); ap.add_argument("--params", default=os.environ.get("PARAMS") or "{}"); ap.add_argument("--stage", default=os.environ.get("STAGE") or "render")
    a = ap.parse_args(argv); params = json.loads(a.params or "{}")
    if a.cmd == "plan":
        try: out = plan(a.run, a.stage, params)
        except BaseException as e:    # the stage job runs the old serial way and reports the real problem
            print(f"plan: {str(e)[:200]}", file=sys.stderr); out = []
        print(json.dumps(out)); return
    if a.beat is None: raise SystemExit("--beat is required")
    cmd_run(a.run, a.beat, a.stage, params)


if __name__ == "__main__":
    main()
