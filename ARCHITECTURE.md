# Studio: how it fits together

```
 Studio (Vercel)  ──GitHub API──▶  GitHub Actions (engine)  ──Kaggle API──▶  Kaggle GPUs
   web/                             .github/workflows/            images, clips, style training
   reads runs/ + releases           writes runs/<id>/run.json
                                    uploads media to GitHub Releases (tag = run id)
```

## Folders
- `studio.yaml`: agent brain and the model chosen for voice, images, clips and music. Studio edits this file.
- `profiles/`: one JSON file per channel (`{id, name, niche, audience, tagline, accent, rules[], banned[], voice}`) plus `index.json` (`default` = the profile new runs use). Every run stores `profileId`; a run without one uses the default. All brand reads go through `engine/profiles.py`.
- `engine/`: Python. `python -m engine.pipeline <stage> --run <id>`.
  - `engine/providers/<kind>/<name>.py`: one file per model. Kinds: `voice`, `images`, `clips`, `music`, `brain`.
  - `engine/agents/`: research, ideas, script, qa and package agents.
  - `engine/reel/`: renderer: craft layer, generic scene template, align, cues, audio mix.
- `runs/<id>/run.json`: the single source of truth for one video (schema below). Committed by the workflow bot.
- `providers.json`: generated list of every provider and its options, which the dropdowns read.
- `web/`: the Studio site (Vercel root directory = `web`). Static `index.html` plus `api/*.js` serverless functions.

## Stages and statuses
`research → ideas → script → approval → render → qa → package`

Stage status is one of `queued`, `working`, `waiting` (needs you, or waiting on Kaggle), `done`, `approved`, `failed`, `parked`.
Workflow `stage.yml` runs one or more stages. The pipeline stops at `approval` (status `waiting`).
Approving dispatches `stage.yml` with `stage=render`, and render runs through to package.
While images or clips are on Kaggle, render is `waiting` with `need:"kaggle"`. `poll.yml` (every 15 min) resumes it.

### Derived mode and autonomous runs
- `brief_source: research | derived` (setting, default `research`). A derived run carries `run.d["brief"]` = `{angle, hook, beats[], scenes[], niche, source_urls[], why_viral}` (scenes in the footage scene schema: text, shot {query, target, alts}, subject). Research is skipped (stage `done`, output `{"skipped": "derived brief", "picked": <minimal story from the brief>}`); ideas keeps the brief's hook as hook A and Nova writes B and C; `writers.script_from_brief` tightens the brief's lines (shots kept) and runs `validate_targets`.
- `engine.pipeline.new_derived_run(brief, niche_report=None, run_id=None, settings=None)` creates such a run (footage, stock, 12 candidates, `autonomous: true`). If the brief names a niche with no profile, `profiles.ensure_from_niche` creates `profiles/<niche-slug>.json` (index first, rolled back on failure); an existing profile is reused, never overwritten.
- Autonomous (`--autonomous` on `python -m engine.pipeline`, or setting `autonomous: true`): ideas output carries `"recommended": "A|B|C"` (A when missing); after the script, approval is recorded as `{"choice": <recommended>, "by": "autonomous"}` and render starts in the same process; no `need: "you"` event for the gate. QA failures still stop packaging.
- Stage `autorun`: research-or-derived, ideas, script, autonomous approval, render, qa in one call (a run whose script already exists resumes at the approval).

## run.json schema (the same as the earlier Mission Control files, plus a few fields)
```json
{
  "id": "run-004", "profileId": "cellshock", "floor": "bio", "brand": "<profile name at creation>", "started": "ISO", "topic": "optional user hint",
  "settings": { "...snapshot of studio.yaml at start..." },
  "stages": {
    "<stage>": {"agent": "scout", "status": "done", "started": "ISO", "finished": "ISO", "output": { "...stage-specific..." }}
  },
  "events": [{"t": "ISO", "agent": "scout", "msg": "text", "need": "you|kaggle|null"}],
  "ratings": {"v1": {"0": 4, "1": 5}},
  "media": {"v1": "https://github.com/.../releases/download/run-004/run-004-v1.mp4"}
}
```
Stage outputs:
- research: `{"picked": {title, source, url, date, why}, "candidates": [...], "sources": [{title, url}]}`
- ideas: `{"hooks": [{id: "A", text}], "angle": "..."}`
- script: `{"hooks": [...], "scenes": [Scene...], "words": n, "seconds": n}`
- approval: `{"choice": "B", "note": "...", "by": "you"}`
- render: `{"file", "duration", "version", "versions": [{name, file, url, what, settings}], "voice", "visuals", "audio"}`
- qa: `{"verdict", "checks": [{name, detail, pass}]}`
- package: `{"title", "description", "tags", "settings": {...}}`

A Scene (written by the script agent and drawn by the generic template):
```json
{"text": "spoken line", "art": "image prompt for this scene",
 "art2": {"prompt": "...", "cue": "word"},
 "overlays": [
   {"type": "title", "text": "HARVARD", "cue": null},
   {"type": "pill", "text": "signals at exact spots", "cue": "exact", "color": "lime"},
   {"type": "tag", "text": "spine", "cue": "spine", "color": "teal"},
   {"type": "list", "items": [{"text": "not an embryo", "mark": "x", "cue": "embryo"}]},
   {"type": "counter", "steps": [{"text": "DAY 1", "cue": "first"}, {"text": "DAY 2", "cue": "two"}]},
   {"type": "pulse", "x": 0.5, "y": 0.5, "cue": "midsection"}
 ],
 "sfx": [{"cue": "Harvard", "kind": "thud"}]}
```
`art2` is an optional second image that crossfades in on its cue word.

## Studio API (`web/api`), password-protected with an HMAC cookie
| Route | Does |
|---|---|
| POST `/api/login` `{password}` | sets cookie |
| GET `/api/runs` | list of `{id, brand, topic, status, updated}` |
| GET `/api/run?id=` | full run.json |
| POST `/api/start` `{topic?, settings?}` | dispatches stage.yml with `stage=research` and a new id |
| POST `/api/approve` `{id, choice, note, edits?, park?}` | dispatches `stage=approve` (the engine records it, then renders) |
| POST `/api/redo` `{id, stage, note, settings?}` | re-runs a stage (e.g. render with a different voice) as a new version |
| POST `/api/rate` `{id, version, scene, stars}` | saves the rating to `runs/<id>/ratings.json` (Studio never writes run.json) |
| POST `/api/poll` | dispatches `stage=poll` (resume Kaggle waits now) |
| GET `/api/media?run=&name=` | 302 to a signed download of a release asset (videos, art) |
| GET/PUT `/api/settings` | reads or writes studio.yaml |
| GET `/api/providers` | providers.json |
| GET `/api/jobs` | recent workflow runs (live status) |

Vercel env vars: `GITHUB_TOKEN` (fine-grained: this repo; Contents RW, Actions RW), `GITHUB_REPO=yongeshay/cellshock`, `STUDIO_PASSWORD`.
GitHub secrets: `ANTHROPIC_API_KEY`, `KAGGLE_API_TOKEN`, `KAGGLE_USERNAME`.

## Adding a model
Make a file in `engine/providers/<kind>/`, subclass the base, and decorate it with `@provider(kind, name, label, options={...})`. Run `python -m engine.providers` to refresh `providers.json`. It then shows up in Studio's dropdowns.

## Infographic format (`render.format: infographic`, the default)
- **Pip** reads the feeds, skips stories that already have a run, and keeps only facts backed by an exact quote from the article (at least 4). Sites that block cloud servers are read through a free reader service.
- **Quill** writes 6-9 short lines: a hook under 9 words, a "But / Here's the catch" twist, and a last line that loops back into the hook. Each line picks visuals from the element list in `engine/agents/writers.py` (`INFO_RULES`).
- A plain **quality gate** (`info_problems`) sends weak drafts back (unfinished lines, too long, no twist, all-icon scenes); up to 3 drafts.
- **Vera** (`vera_fix`) rewrites any line that adds a claim not in the facts, keeping the line's job (hook, twist, loop).
- `sanitize_infographic` + `check_numbers` (pipeline) drop unknown elements and any chart number that is not in the facts.
- `engine/reel/infographic.py` **lays itself out**: the writer chooses *what* to show, the template decides *where and how big* (hero / stacked / support slots), shows something on the first frame of every scene, and puts a quiet "FOLLOW <PROFILE NAME>" tag on the last line instead of a spoken follow line. Set `"auto_layout": false` in a spec to use the writer's positions.
- Music comes from `engine/music/*.ogg` (MusicGen tracks), voice from Kokoro with `engine/speech.py` fixing abbreviations (U.S. → US).
- The free Gemini tier hits per-minute limits; the brain waits and retries rather than falling back to the weakest model.

## Footage format: clips are scored against the shot (`engine/retrieval.py`)
- Every footage scene has a `target`: at most 12 plain words for what the camera should show, no brand words. Quill writes it; older scenes get one derived from `screen`, then `shot.query`.
- The `stock` provider gathers 12 candidates per beat, drops clips under 1.2 s and clips that barely move (below the 20th percentile of mean frame-difference across the run's whole candidate pool), then scores the middle frame of each against the target with open_clip ViT-B/32 (LAION-2B `laion2b_e16` weights; SigLIP if open_clip cannot load). `torch`, `torchvision`, `open_clip_torch`, `transformers`, `sentencepiece` and `protobuf` are pinned in `requirements.txt` and installed in the build; the weights are fetched once by `python -m engine.models` and kept in the Actions model cache.
- Threshold: calibrated on 67 hand-matched pairs across 5 niches, stored as frames in `calibration/`; the default is the 10th percentile of the matched scores, and the false-positive rate is reported in `runs/_calibration.json`. A profile's `clip_threshold` (settable in the Studio's Profile card) overrides it. Calibrate with the `calibrate` stage.
- Threshold gate: a clip scoring under the beat's threshold is never cut and never sent to a vision model, and cannot be used. No clip at the threshold: one retry with a synonym-expanded query. Still none: the beat gets NO footage, is `weak` with `weak_reason` "no clip at threshold" (or "no clip passed the check" when clips at the threshold were all rejected by the vision check), and QA shows a "Footage match" warning naming the beat. No clip is used twice in a run.
- Subject validation: each scene has a `subject`, the one concrete noun the camera must show. `retrieval.validate_targets` requires every subject word to appear in the target (a trailing s/es difference is fine); a missing subject is a failure. Failing targets are rewritten in one batched brain call (twice at most), then the subject is put at the start of the target. A scene with no subject gets one from the last word of its shot query. The render stage runs it with no brain call, so old runs are checked too, and records the changes in the run events.
- 4-frame scoring: besides the 1-second burst at the middle (motion, watermark frames), `probe` reads single frames at 20/40/60/80% of the clip. CLIP scores all of them in one call; a candidate's score is the best frame (`scores` lists all four, `best_t` is the time of the best). The cut is centred on `best_t`. The pool keeps every frame's embedding (`vecs`), so `rescore` takes the max too (old pools with only `vec` still work).
- Vision check of the CUT clip (`engine/confirm.py` `check_clip`, `engine/watermark.py`, `engine/vision.py`): only the best candidate at the threshold is cut (`stock.cut`, 9:16, silent); 3 frames of the cut file (10/50/90%) go to the vision model in ONE image call whose prompt never holds the target or subject. Per frame it answers the blind description `{things, seen}` and a watermark box (or null), plus `watermark_present`, `watermark_confidence`, `watermark_what`. ONE text-only judge call then compares the descriptions with the shot's subject and target (`subject_visible`: clearly -> at least 0.8, no -> at most 0.2). Verdict: the subject must score 0.6 or more in at least 2 of the 3 frames AND the watermark rule must hold. Each call is retried once after 10 s. Everything is stored on the candidate as `vision` = `{frames, ok_frames, score, subject, watermark: {present, confidence, boxes, static, location, what, action}, action: ok|crop|reject, reason, crop, provider, judge_provider}`; a failed call stores `{error, action: "ok"}` (the clip is kept and QA warns). A reject deletes the cut file, `accept` returns "not confirmed after cut" or "watermark", `match` logs one line saying why and counts it in one streak per beat with a cap of 3 in a row (`weak_reason`: `watermark cap` if all were watermarks, else `quality cap`). The `confirm` stage runs the real model on `tests/fixtures/confirm` (3 frames per case, one call each) and writes `runs/_confirm.json`.
- Threshold rule: a profile's `clip_threshold` (the shipped profile sets 0.26 itself, so that wins there); else, for the calibrated model, `threshold` in `runs/_calibration.json` (0.2777 = the p10 of the 67 matched scores, so 10% of matched pairs are falsely weak; miss rate 0.1045, false-positive rate 0.0068); else `default`. `calibrate` keeps a hand-set `threshold` and prints and stores the miss and false-positive rates at it.
- Every candidate (score, duration, motion, reject reason) is saved in `run.json` under `retrieval[beat]`; the version gets a `retrieval` summary. The whole candidate pool, with each clip's embedding, is saved beside it in `runs/<id>/pool.json` (`run.json` points to it under `retrieval_pool`). The `rescore` stage scores that pool again, with new targets or a new threshold, without fetching anything.
- Watermarks (`engine/watermark.py`): checked on the cut clip in the same single image call as the subject (no source-frame check, no post-render re-scan). Above 0.7 confidence the clip is rejected ("watermark"). The one exception: the mark is in all 3 frames, in the same place, wholly inside the outer 15% of the frame; then the clip is kept and `watermark.zoom_crop` re-encodes the cut once: the band on that side plus the same amount from the other axis (centred) is cropped away and the picture is scaled back to the clip's own size (1080x1920 stays 1080x1920). QA lines "Watermarks" and "Footage confirmation" are built from the stored `vision` of each chosen clip (`watermark.chosen_results`, `confirm.qa_check`; no model call): a chosen clip with a watermark verdict of reject is a hard QA fail (QA stage `failed`, no upload package; should not happen), a chosen clip whose vision call errored, or that no vision model could look at, is a warning. With no vision model at all, clips are chosen by CLIP score above the threshold alone and QA says so. Clips delivered by the grabber are checked again: on render each one goes through `check_clip` (`pipeline.confirm_delivered`) and the result is stored as the chosen candidate's `vision`. The `watermarks` stage runs the real model on `tests/fixtures/watermark` and writes `runs/_watermark.json`.
- Vision providers (`engine/vision.py`): `Vision(brain_cfg)` offers `look(prompt, images)` and `judge(prompt)` and tries, in order, the configured brain (gemini), `openai_compat` when `OPENAI_COMPAT_API_KEY` is set (vision model from the cfg key `vision_model`, default `qwen/qwen2.5-vl-72b-instruct:free` on OpenRouter; images as `image_url` data URIs), then `claude` when `ANTHROPIC_API_KEY` is set (`claude-haiku-5-5`). Failover is fast: each provider is asked once per call, and a 429 (per-minute or daily) or a 503 moves to the next provider at once; nothing sleeps inside a provider (while `Vision` calls gemini / claude / openai_compat their own retry waits are turned off for that thread; the judge call also passes `retries=0` to `openai_compat.ask`, which now takes `retries` and honours `BRAIN_NO_RETRY`; other callers keep the old retries). A daily-quota error (Gemini "daily free quota of every model is used up", a message with "per day") marks the provider exhausted for the rest of the process (`vision.EXHAUSTED`). Only when every provider that could be asked answered a per-minute 429 does `Vision` wait 15 s and go round again, 3 rounds in all, then `VisionUnavailable`; a missing key skips a provider. `vision.provider` and `judge_provider` on each result say who answered. No defaults are in `studio.yaml`. The `accuracy` stage (`engine/accuracy.py`) runs `check_clip` on the frozen 40-pair set `calibration/fixed40/` (each frame three times: one image call, one judge call; predicted good = subject verdict ok) and writes `runs/_accuracy.json`; the `sources` stage writes `runs/_sources.json` (what `s_pexels` / `s_pixabay` return for three test queries). Neither takes a run id.
- One job per beat (`engine/beats.py`, `.github/workflows/stage.yml`): Studio still dispatches `stage.yml` with `stage=approve|render`. Job `plan` (checkout + pyyaml only) runs `python -m engine.beats plan` and prints the beat numbers when the run's footage provider is `stock` (else none). Job `beat` is a matrix over them (`max-parallel` 10, `fail-fast` false; same secrets, ffmpeg, pip and model caches) running `python -m engine.beats run --run X --beat N`: the whole per-beat routine of `stock.find` (search, probe, CLIP gate, cut, vision check, cap of 3, synonym retry) with no voice yet, so the cut is `max(3.5, words / 2.6 + 1.5)` s (the reel loops a short clip) and the motion floor comes from that beat's own pool. It writes `work/<run>/beats/NN/` (`clip.mp4`, `record.json`, `pool.json`, `credit.json`, `log.json`) and uploads it as artifact `beat-NN` (1 day); it never commits. Job `stage` (`needs: [plan, beat]`, runs even when beats failed) downloads `beat-*` into `work/<run>/beats/` and runs the stage as before; `finish_render` records the voice, then `beats.merge` copies each clip to `clips/NN.mp4` and builds `retrieval`, the pool and the credits in scene order instead of calling `footage.find`. A beat with no result, or an unfinished one, is run again in-process (log line says so); when two beats chose the same clip the higher CLIP score keeps it (the lower beat number on a tie) and the other beat is run again without any clip another beat holds. With no `beats/` results (local runs, other providers) the old serial `find` runs. Speed: the `beat` and `stage` jobs get ffmpeg from a static BtbN GPL build (GitHub release, `actions/cache` key `ffmpeg-static-linux64-gpl-v1`, on PATH; `apt-get` with a 180 s timeout only when the download fails), not from apt. Inside a beat `retrieval.match` searches serially but probes candidates in a thread pool (`PROBE_WORKERS` 6) and keeps them in search order, so candidates, scores and the record equal the serial result; remote reads go through `retrieval.RateLimiter` (`RATE` 4 a second per host, shared by all threads; 429/503 backoff and `STRIKES` are lock-protected). Each beat has a time budget (`BEAT_BUDGET` seconds, default 420; 240 for an in-process re-run at assembly): once spent, nothing new is searched or probed (the synonym retry included), the best already scored clips are still cut and checked (cap as usual), and a beat with nothing usable is `weak` with `weak_reason` "time budget" (logged).
- Contact sheet (`engine/contact.py`): each render saves its scene times in the version (`timeline`) and uploads `<run>-<version>-sheet.jpg`, one tile per scene taken at the middle of that scene.
- `run.json` is written atomically (temp file in the same folder, then swapped in): a failed save leaves the previous file untouched.
- Sources, in order: `pexels` (needs `PEXELS_API_KEY`), then `pixabay` (needs `PIXABAY_API_KEY`), then `mixkit` (mixkit.co, no key and no API: `s_mixkit` fetches the search listing page and `parse_mixkit` reads the file URLs out of the HTML; the layout is unverified until an Actions `sources` run), then `archive` (Internet Archive, no key) to fill what is missing. Vertical clips come first. A source without its key is skipped. Every remote ffmpeg/ffprobe read (`retrieval.net`) and every urllib download from Pixabay or Mixkit sends a browser User-Agent and a Referer (the Pixabay CDN refused the default one: run-016 'unreadable' clips); Pixabay candidates carry `probe_url` (the medium rendition, read for scoring) next to `fetch` (the best one, cut). A probe that fails stores `error` (last 200 chars of ffmpeg's stderr) on the candidate, and the beat log counts `N unreadable (source n, ...)`. The `sources` stage also probes the first 3 'elephant walking' results of each source and writes ok/error per item under `probe` in `runs/_sources.json`. Wikimedia Commons refuses video downloads from cloud servers, so it is skipped after the first refusal.

## Footage format: reframing to 9:16 (`engine/reframe.py`)
- Cuts are found first (ffmpeg scene score); each shot is reframed on its own and the shots are joined again.
- Per shot, frames are sampled every 0.5 s and the subject is looked for in order: people, animals (YOLOv8n), the one most prominent object (YOLOv8n), then saliency. One confident detection is enough; otherwise it must be seen in two frames.
- People: the region comes from MediaPipe Pose keypoints, in priority order: head, then torso (up to 6% of the shoulder width may be cropped), then hands (both if they fit the window, otherwise one, otherwise none). YOLOv8n only confirms that a person is there; a person it sees without keypoints anywhere in the shot is shown with `fit`. When keypoints drop out for a frame, head and torso are estimated from the YOLO box so the window can keep following.
- The window is worked out for every sampled frame, clamped inside the picture, smoothed with a 5-sample moving average, then pulled back wherever smoothing would let the subject slip out. The path is saved per shot (`path`, `tracked`, `hands_kept`).
- `crop`: the largest 9:16 window, following the subject, 10% headroom above and 25% below for captions, kept inside the frame. `fit`: subject wider than the window, a person without keypoints, or an object covering over 60% of the frame, shown whole. `pan`: subject taller than the window, fit to width and pan from the subject's nearest edge toward its centre of mass, always passing over heads and hands. `blur`: last resort only, when nothing at all is found.
- `fit` and `blur` put the sharp layer at 96% size with a 24 px feathered edge over one held, heavily blurred frame of the shot.
- The crop window is resampled once, straight to 1080x1920 (480 wide when the window itself is under 480 px wide), at the source frame rate, with no intermediate encode unless a short clip has to be looped. Never black bars.
- A shot whose subject was found in under half the sampled frames is logged and saved with `weak_detection: true`. Poses with the head below the body are discarded. What was done is saved per clip in `retrieval[beat].candidates[].reframe`.
- `mediapipe` and `onnxruntime` are pinned in `requirements.txt`; the YOLOv8n weights are in `engine/weights/yolov8n.onnx` and run on `onnxruntime` (AGPL-3.0, see `engine/weights/README.md`).
- Used by the `stock` provider when it cuts a clip, and on clips delivered by the grabber when the engine picks them up.

## Autonomous loop (`engine/autoloop/`, `.github/workflows/autoloop.yml`)
`python -m engine.autoloop.loop --autonomous --dispatch --save [--niches-count 3] [--per-platform 5] [--top 25] [--reels 12]` runs, in order: niches -> ingest (top N niches) -> teardown -> `briefs.run(top)` (writes `briefs.json`, makes one derived autonomous run per brief) -> for the first `--reels` runs in briefs order: stage `autoscript` in-process, then `gh workflow run stage.yml --ref <branch> -f stage=render -f run_id=<id> -f params={}`. Every phase appends `{"t","phase","ok","detail"}` to `data/autoloop/loop_log.jsonl`; a phase that raises (SystemExit included) is logged and the loop goes on. The loop's own model calls go to `data/autoloop/usage.jsonl`.
- **Human gate.** Without `--autonomous` nothing is scripted or dispatched (and `briefs.run` is called with `dry=True`); `--dispatch` needs `--autonomous`.
- **Stage `autoscript`** (`pipeline.do_autoscript`): derived run -> brief as research -> ideas -> script -> approval `{"choice": recommended hook, "by": "autonomous"}`; it STOPS before render so the render is dispatched on its own and fans out per beat (plan / beat / stage jobs of `stage.yml`). Idempotent: finished stages are not redone, an approved or rendered run is left alone. It also saves `settings.model_budget_usd` (0.08) in the run.
- **Ledger** (`data/autoloop/ledger.json`, caps in `budget.py`): before scripting and again before dispatching, `can_reel()` (25) and `can_spend(0.08)` must hold or the reels stop for good. A successful dispatch reserves $0.08 as spend and counts the reel; a failed one counts nothing. The cost of each autoscript (run cost delta) is added to the ledger spend. The run has to be on the branch before its render is dispatched, so with `--save` the loop commits and pushes (`.github/save.sh`, which also adds `data/autoloop/` without media) after every phase and before each dispatch. If the save fails the dispatch is skipped.
- **Per-process model cap** `MODEL_BUDGET_USD` (`engine/usage.py`, checked in `engine/providers/brain/claude.py` before every call): the process's own recorded spend (calls merged from beat jobs do not count) plus a conservative estimate of the next call (prompt at 1 token / 3 characters, images a flat 1600 tokens, the FULL `max_tokens` at the output price, 5 web searches at $0.01 when the search tool is on) must stay under the cap, else `SystemExit("model budget reached: ...")`. Not set = no cap; not a number = error. Loop job: the workflow sets it to the ledger's remaining spend. Render of a derived run: `stage.yml` reads `settings.model_budget_usd` of the run (`python -m engine.usage budget --run ID --role beat|stage --beats N`, only for stages render/approve) -> beat jobs get 60% of it split over the 10 beat slots (0.0048 each for 0.08), the stage job (assembly, QA, package) gets the other 40% (the whole budget when there are no beat jobs), so the total never exceeds the run's budget. Small caps degrade, not crash, the QA fact-check and the package (they catch the exit and report "could not run").
- **Stage `autoloop_report`** (no run): writes `data/autoloop/report.json` from `niches.json`, `coverage.json`, `briefs.json`, `ledger.json`, `loop_log.jsonl`, the teardown count per platform and, for each run in `briefs.json`, its stage statuses, video file and release asset URL, QA verdict, cost and providers. Totals: calls, input/output tokens, est_usd (loop + all runs), reels generated, teardowns by platform, briefs. Start it from `stage.yml` with stage `autoloop_report`.
- **Stage `autoloop` of `stage.yml`**: same job as `autoloop.yml` (GitHub cannot dispatch a workflow that is not on the default branch, `stage.yml` is); `params` JSON may carry `niches_count`, `per_platform`, `top`, `reels`; plan/beat/stage are skipped and it uses its own concurrency group `autoloop-<ref>`.
- **Workflow `autoloop.yml`**: one job, 150 minutes, inputs `niches_count`, `per_platform`, `top`, `reels`; `contents: write` + `actions: write`; secrets `ANTHROPIC_API_KEY`, `APIFY_TOKEN` (may be empty), `PIXABAY_API_KEY`, `PEXELS_API_KEY`; `GH_TOKEN` is the job token. A final `save.sh` step runs `if: always()` and `data/autoloop/loop_log.jsonl` + `coverage.json` are uploaded as an artifact.
