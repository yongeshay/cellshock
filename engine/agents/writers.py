"""The writing agents. Each takes the run and the brain, and returns that stage's output (see ARCHITECTURE.md)."""
import copy, datetime, json, re

EXAMPLE_SCENES = [
    {"text": "Harvard just grew the beginnings of a human midsection from stem cells.",
     "art": "glowing translucent human torso made of thousands of tiny luminous teal cells, the midsection forming from a swirling cluster of stem cells",
     "overlays": [{"type": "title", "text": "HARVARD", "cue": "Harvard"}, {"type": "pulse", "x": 0.5, "y": 0.53, "cue": "midsection", "color": "teal"}],
     "sfx": [{"cue": "Harvard", "kind": "thud"}, {"cue": "midsection", "kind": "ding"}]},
    {"text": "So a team at Harvard placed signals at exact spots, for just the first two days.",
     "art": "top-down microscope view of a dense field of round translucent cells, three bright glowing signal points",
     "overlays": [{"type": "pill", "text": "signals at exact spots", "cue": "exact", "color": "lime"},
                  {"type": "counter", "steps": [{"text": "DAY 1", "cue": "first"}, {"text": "DAY 2", "cue": "two"}], "color": "pink"}],
     "sfx": [{"cue": "signals", "kind": "ding"}, {"cue": "first", "kind": "pop"}, {"cue": "two", "kind": "pop:1100"}]},
    {"text": "Then the cells built their own control centres and took over, stretching into a trunk-like shape with the starting tissues for the spine, kidneys and heart, lined up in order.",
     "art": "a round cluster of translucent cells with two bright pulsing lime glowing centres inside",
     "art2": {"prompt": "an elongated upright glowing tissue structure made of cells, a segmented spine-like column down its centre, small kidney buds, a heart bud near the top", "cue": "stretching"},
     "overlays": [{"type": "pill", "text": "own control centres", "cue": "control", "color": "lime"}, {"type": "pill", "text": "trunk-like shape", "cue": "trunk", "color": "teal"},
                  {"type": "tag", "text": "spine", "cue": "spine", "color": "teal"}, {"type": "tag", "text": "kidneys", "cue": "kidneys", "color": "pink"}, {"type": "tag", "text": "heart", "cue": "heart", "color": "lime"}],
     "sfx": [{"cue": "control", "kind": "pop"}, {"cue": "stretching", "kind": "whoosh"}, {"cue": "spine", "kind": "pop:900"}, {"cue": "kidneys", "kind": "pop:1000"}, {"cue": "heart", "kind": "pop:1150"}]},
    {"text": "It's not an embryo, and it's not organs. The lead scientist calls it a first step.",
     "art": "a small glowing tissue sample in a clear round lab dish under a microscope lens, soft beam of light",
     "overlays": [{"type": "list", "items": [{"text": "not an embryo", "mark": "x", "cue": "embryo"}, {"text": "not organs", "mark": "x", "cue": "organs"}, {"text": "a first step", "mark": "v", "cue": "first"}]}],
     "sfx": [{"cue": "embryo", "kind": "thud"}, {"cue": "organs", "kind": "thud"}, {"cue": "first", "kind": "ding"}]},
    {"text": "Follow {brand} for {tagline}.", "art": None, "no_captions": True,
     "overlays": [{"type": "end", "cue": "Follow", "cue2": "{brand_first}"}], "sfx": [{"cue": "{brand_first}", "kind": "thud"}]},
]

SCENE_RULES = """Scene JSON rules:
- 5-7 scenes, 30-45 seconds spoken in total (about 2.6 words per second). Scene 0 is the hook (one punchy sentence, under 3 s). Last scene is the follow line with overlay {"type":"end","cue":"Follow","cue2":"<first word of brand>"}, "art": null, "no_captions": true.
- "art": a vivid prompt for an AI illustration of that scene (no text, no people's faces, no logos). "art2" (optional): {"prompt","cue"} second image that switches in on a cue word when the scene changes subject.
- "overlays" use only these types: title (scene 0 only, 1 word), pill (short phrase at top, max 5 words), tag (short labels, max 4 per scene), list (items with mark x | v | >), counter (steps), pulse (x,y 0-1 position of the subject in the art).
- Every overlay and sfx has a "cue": a word that appears EXACTLY in that scene's text; it appears the moment that word is spoken.
- sfx kinds: thud, ding, pop, pop:<hz>, whoosh. 2-4 per scene.
- colors: teal, lime, pink, sky, white."""


def today(): return datetime.date.today().isoformat()


def branded(text, brand):
    """Fill brand placeholders in the house-style examples from the run's profile."""
    name = brand.get("name", "")
    return (text.replace("{brand_first}", (name.split() or [""])[0]).replace("{brand}", name).replace("{tagline}", brand.get("tagline", ""))
            .replace("{BRAND}", name.upper()))


def research(brain, brand, topic, past_topics, feeds_list=None, search=None):
    """Pip prefers stories that are surprising, easy to picture and full of concrete numbers (they make the best infographics)."""
    if search is None: search = getattr(brain, "can_search", False) and brain.cfg.get("web_search", True)
    if not search: return research_from_feeds(brain, brand, topic, past_topics, feeds_list or [])
    sys = f"You are Pip, the trend scout for {brand['name']}, a short-form video channel. {brand.get('rules', '')}"
    p = (f"Today is {today()}. Find 5 real, verifiable news items from the last 30 days that would make a great 30-45 s explainer. "
         + (f"Focus on this topic from the producer: {topic}. " if topic else "")
         + "Prefer peer-reviewed papers or official university/company releases; give the primary source URL. "
         + (f"Do not repeat these past topics: {', '.join(past_topics)}. " if past_topics else "")
         + 'Return JSON: {"candidates":[{"title","source","url","date","why","facts":["key verified facts with numbers"]}],"picked":<index of best>,"sources":[{"title","url"}]}')
    r = brain.ask_json(sys, p, role="research", purpose="research_search", search=True, max_tokens=8000)
    c = r["candidates"]; k = int(r.get("picked", 0))
    sources = r.get("sources") or [{"title": x["source"], "url": x["url"]} for x in c]
    for ref in (brain.last_citations() if hasattr(brain, "last_citations") else []):   # pages the web search actually cited
        if ref["url"] not in {x.get("url") for x in sources}: sources.append(ref)
    return {"picked": c[k], "candidates": c, "sources": sources}


def research_from_feeds(brain, brand, topic, past_topics, feeds_list):
    """No web search needed: read the news feeds, let the brain pick, then read the picked article for exact facts."""
    from engine import feeds
    news = feeds.items(feeds_list)
    news = [n for n in news if n["title"] not in set(past_topics or [])]   # never redo a story
    if not news: raise SystemExit("No news found in the research feeds (check research.feeds in studio.yaml).")
    sys = f"You are Pip, the trend scout for {brand['name']}, a short-form video channel. {brand.get('rules', '')}"
    listing = "\n".join(f"[{k}] {n['date']} | {n['title']} | {n['summary'][:240]}" for k, n in enumerate(news))
    p = (f"Today is {today()}. Here are recent news items:\n{listing}\n\n"
         + (f"The producer wants this topic: {topic}. " if topic else "")
         + (f"Do not repeat these past topics: {', '.join(past_topics)}. " if past_topics else "")
         + "Choose the 5 items that would make the most SHAREABLE 30 s explainers for regular people: a surprising result, concrete numbers, "
         "something anyone can picture (animals, the body, food, everyday life), and a clear 'why it matters'. Avoid incremental or abstract results. "
         'Return JSON: {"candidates":[{"index":<n>,"why":"one line"}],"picked":<position in candidates of the best>}')
    r = brain.ask_json(sys, p, role="research", purpose="research_pick")
    cands = [dict(news[c["index"]], why=c.get("why", "")) for c in r["candidates"] if 0 <= int(c["index"]) < len(news)]
    order = [int(r.get("picked", 0))] + [k for k in range(len(cands)) if k != int(r.get("picked", 0))]
    best, f, facts = None, None, []
    for k in order:   # first candidate whose article we can actually read AND whose facts are backed by exact quotes
        if k >= len(cands): continue
        c = cands[k]; text = feeds.article_text(c["url"])
        if len(text) < 800: print("article unreadable, skipping:", c["url"]); continue
        p2 = (f"Article: {c['title']} ({c['url']})\n{text}\n\n"
              "Extract 6 to 10 facts, only what the article states (prefer ones with numbers, names, places, comparisons). Every fact MUST include an exact quote copied word for word from the article above (8-30 words) that proves it. "
              'Return JSON: {"source":"journal or institution","date":"YYYY-MM-DD","facts":[{"fact":"fact with numbers and names","quote":"exact words from the article"}],'
              '"paper_url":"link to the paper if the article gives one, else empty","what_it_is_not":{"fact":"limits or caveats stated","quote":"exact words"}}')
        f = brain.ask_json(sys, p2, role="research", purpose="research_facts")
        flat = lambda x: re.sub(r"[^a-z0-9]+", " ", x.lower()).strip()
        body = flat(text)
        facts = [x["fact"] for x in f.get("facts", []) if isinstance(x, dict) and len(flat(x.get("quote", ""))) > 20 and flat(x["quote"]) in body]
        lim = f.get("what_it_is_not") or {}
        if isinstance(lim, dict) and lim.get("quote") and flat(lim["quote"]) in body: facts.append(f"Limits: {lim['fact']}")
        print(f"{c['title']}: {len(facts)} facts backed by exact quotes (of {len(f.get('facts', []))})")
        if len([x for x in facts if not x.startswith("Limits")]) >= 4: best = c; break
    if best is None: raise SystemExit("No candidate story had at least 4 facts backed by exact quotes from a readable article.")
    picked = {"title": best["title"], "source": f.get("source", ""), "url": best["url"], "date": f.get("date") or best["date"], "why": best.get("why", ""), "facts": facts}
    sources = [{"title": best["title"], "url": best["url"]}] + ([{"title": "Paper", "url": f["paper_url"]}] if f.get("paper_url") else [])
    return {"picked": picked, "candidates": [{"title": c["title"], "source": c["feed"], "url": c["url"], "date": c["date"], "why": c.get("why", "")} for c in cands], "sources": sources}


def ideas(brain, brand, research_out):
    sys = f"You are Nova, the idea scorer for {brand['name']}. You write scroll-stopping hooks that stay 100% accurate. {brand.get('rules', '')}"
    p = (f"Story: {json.dumps(research_out['picked'])}\nWrite 3 different opening hooks (each one sentence, under 14 words, no clickbait lies) "
         'and the angle that makes regular people care. Also say which hook you recommend (the most accurate one that would stop the scroll). '
         'Return JSON: {"hooks":[{"id":"A","text":"..."},{"id":"B","text":"..."},{"id":"C","text":"..."}],"angle":"...","recommended":"A|B|C"}')
    return brain.ask_json(sys, p, role="write", purpose="ideas")


def ideas_derived(brain, brand, brief):
    """Derived mode: the brief's hook is hook A as given; Nova writes two alternatives (B, C) and marks the one she recommends."""
    sys = f"You are Nova, the idea scorer for {brand['name']}. You write scroll-stopping hooks that stay 100% accurate. {brand.get('rules', '')}"
    p = (f"The brief for this video: angle: {brief.get('angle', '')}\nWhy it works: {brief.get('why_viral', '')}\nBeats: {json.dumps(brief.get('beats', []))}\n"
         f"Hook A (from the brief, keep as is): {brief['hook']}\n"
         "Write 2 different opening hooks, B and C (each one sentence, under 14 words, no clickbait lies, only what the beats support). "
         "Then say which of A, B, C you recommend. "
         'Return JSON: {"hooks":[{"id":"B","text":"..."},{"id":"C","text":"..."}],"recommended":"A|B|C"}')
    r = brain.ask_json(sys, p, role="write", purpose="ideas")
    alts = [h for h in (r.get("hooks") if isinstance(r, dict) else r) or [] if isinstance(h, dict) and h.get("text") and h.get("id") != "A"][:2]
    hooks = [{"id": "A", "text": brief["hook"]}] + [{"id": i, "text": h["text"]} for i, h in zip("BC", alts)]
    rec = str(r.get("recommended") or "A").strip().upper()[:1] if isinstance(r, dict) else "A"
    return {"hooks": hooks, "angle": brief.get("angle", ""), "recommended": rec if rec in {h["id"] for h in hooks} else "A"}


def script(brain, brand, research_out, ideas_out, note=None):
    sys = f"You are Quill, the scriptwriter for {brand['name']}. Plain words a 12-year-old follows, exact facts, a reason to care. {brand.get('rules', '')}"
    p = (f"Story: {json.dumps(research_out['picked'])}\nAngle: {ideas_out.get('angle')}\nHooks: {json.dumps(ideas_out['hooks'])}\n"
         f"Brand: {brand['name']} — tagline '{brand.get('tagline', '')}'.\n{SCENE_RULES}\n"
         + (f"Producer's note for this rewrite: {note}\n" if note else "")
         + f"Example scenes in the house style:\n{branded(json.dumps(EXAMPLE_SCENES), brand)}\n"
         'Write the full script with scene 0 using hook A. Return JSON: {"scenes":[...]}')
    out = brain.ask_json(sys, p, role="write", purpose="script", max_tokens=8000)
    scenes = out["scenes"]
    words = sum(len(s["text"].split()) for s in scenes)
    return {"hooks": ideas_out["hooks"], "scenes": scenes, "words": words, "seconds": round(words / 2.6)}


def fact_check(brain, brand, research_out, scenes):
    sys = f"You are Vera, the fact checker for {brand['name']}. Be strict."
    p = (f"Source facts: {json.dumps(research_out['picked'])}\nScript lines: {json.dumps([s['text'] for s in scenes])}\n"
         'Does every claim match the source? Return JSON: {"pass":true|false,"detail":"one sentence; name any wrong claim"}')
    return brain.ask_json(sys, p, role="factcheck", purpose="fact_check")


SNUG_RULES = """Format: calm 'real footage' short, about 60 seconds, 150-170 words in total.
- Structure: (1) Visual hook, 0-10 s: describe what is happening in the very first clip, plainly, as if the viewer is watching it. (2) The twist or surprising fact, 10-25 s. (3) Wider context, 25-60 s: calm, conversational, easy facts that help a regular person understand why it matters. End with one soft line: "Follow {brand} for more." No hype words, no questions to the viewer, no exclamation marks.
- Split the narration into scenes of ONE short sentence or clause each (6-14 words, 2-4 seconds spoken). Every scene is one camera shot.
- For each scene give "shot": {"query": "2-5 word stock-footage search (what the camera literally sees)", "alts": ["2 other searches"], "science": true|false}. Use science=true when the shot should be real science imagery (microscopy, cells, lab equipment, DNA, organs); false for everyday footage (people, hospitals, nature, city).
- For each scene also give "target": at most 12 words saying exactly what the camera sees in that shot, using concrete nouns and actions only (e.g. "gloved hand holding a small tube of blood"). No brand or channel names, no abstract words, no text on screen. Clips are scored against this sentence, so write what a matching frame looks like.
- For each scene also give "subject": the ONE concrete noun the camera must show (one or two words, the main thing seen, e.g. "turbines", "rocket", "jellyfish"). The target MUST contain the subject word(s), so the clip can be checked against it.
- Shots must be filmable or findable as real footage: no text, no diagrams, no impossible imagery. Vary them: wide, close-up, hands, equipment, the subject.
- Queries must name a concrete THING or ACTION the camera sees (e.g. "cells dividing microscope", "gloved hand pipette", "petri dish close up", "surgeon hands operating", "x-ray spine"), never a person talking, explaining or reacting, and never abstract ideas ("hope", "future", "research"). For abstract lines, show a related object or process instead.
- Optional "overlays": at most one {"type":"pill","text":"short number or name","cue":"word in that line"} in a few scenes, for a key number or the journal. No other overlay types."""


def _target_regenerator(brain, sys):
    """One batched call that rewrites only the targets that do not contain their subject (used by validate_targets)."""
    def regenerate(failing):
        p2 = ("These scenes of a real-footage short have a target that does not contain its subject (or have no subject). For each, give the ONE concrete noun the camera must show "
              "(\"subject\", one or two words) and rewrite \"target\": at most 12 words saying exactly what the camera sees, concrete nouns and actions only, no brand or channel names, "
              "no text on screen, and it MUST contain the subject word(s). Keep what the scene's line and shot query are about.\n"
              f"Scenes: {json.dumps(failing)}\n"
              'Return JSON: {"scenes":[{"beat":0,"subject":"...","target":"..."}]} with the same "beat" numbers, one entry per scene above.')
        r = brain.ask_json(sys, p2, role="write", purpose="script_targets", max_tokens=2000)
        return {int(x["beat"]): {"subject": x.get("subject"), "target": x.get("target")} for x in (r.get("scenes") if isinstance(r, dict) else r) or [] if isinstance(x, dict) and "beat" in x}
    return regenerate


def script_snug(brain, brand, research_out, ideas_out, note=None):
    sys = f"You are Quill, the scriptwriter for {brand['name']}. You write calm, clear, fascinating narration for real-footage shorts. Exact facts only. {brand.get('rules', '')}"
    p = (f"Story: {json.dumps(research_out['picked'])}\nAngle: {ideas_out.get('angle')}\nHook ideas: {json.dumps(ideas_out['hooks'])}\n"
         + f"Channel: {brand['name']}, tagline '{brand.get('tagline', '')}'.\n"
         + SNUG_RULES.replace("{brand}", brand["name"]) + "\n"
         + (f"Producer's note for this rewrite: {note}\n" if note else "")
         + 'Return JSON: {"scenes":[{"text":"...","target":"...","subject":"...","shot":{"query":"...","alts":["...","..."],"science":true},"overlays":[]}]}')
    out = brain.ask_json(sys, p, role="write", purpose="script", max_tokens=8000)
    scenes = out["scenes"]
    for s in scenes: s.setdefault("overlays", []); s["sfx"] = []
    from engine import retrieval
    retrieval.ensure_targets(scenes, [brand["name"]])   # max 12 words, no brand words; falls back to the shot query

    regenerate = _target_regenerator(brain, sys)
    retrieval.validate_targets(scenes, [brand["name"]], regenerate)
    words = sum(len(s["text"].split()) for s in scenes)
    return {"hooks": ideas_out["hooks"], "scenes": scenes, "words": words, "seconds": round(words / 2.6), "format": "footage"}


def script_from_brief(brain, brand, brief, ideas_out=None, note=None):
    """Derived mode: the brief's scenes (text + shot + target + subject) become the final scenes in the same schema script_snug returns.
    The brief's beats and shots are kept as they are; the brain only tightens each line (about 2.6 words per second, the snug rules), then validate_targets runs."""
    scenes = copy.deepcopy([s for s in (brief.get("scenes") or []) if isinstance(s, dict) and s.get("text")])
    if not scenes: raise SystemExit("The brief has no scenes to write a script from.")
    sys = f"You are Quill, the scriptwriter for {brand['name']}. You write calm, clear, fascinating narration for real-footage shorts. Exact facts only. {brand.get('rules', '')}"
    p = (f"Brief angle: {brief.get('angle', '')}\nBeats: {json.dumps(brief.get('beats', []))}\n"
         f"Channel: {brand['name']}, tagline '{brand.get('tagline', '')}'.\n"
         + SNUG_RULES.replace("{brand}", brand["name"]) + "\n"
         "The scenes and their shots are already chosen. Do NOT add, remove or reorder scenes and do NOT change any shot. Only tighten each scene's spoken line: "
         "one short sentence of 6-14 words (about 2.6 words per second), plain words, no hype, no questions to the viewer, no exclamation marks, keep every fact and number as the brief states it. "
         "The last scene ends with the soft follow line.\n"
         + (f"Producer's note for this rewrite: {note}\n" if note else "")
         + f"Scenes: {json.dumps([{'i': i, 'text': s['text'], 'shot': s.get('shot')} for i, s in enumerate(scenes)])}\n"
         'Return JSON: {"lines":[{"i":0,"text":"..."}]} with one entry per scene.')
    out = brain.ask_json(sys, p, role="write", purpose="script", max_tokens=8000)
    got = (out.get("lines") or out.get("scenes") or []) if isinstance(out, dict) else (out or [])
    for x in got:
        if isinstance(x, dict) and str(x.get("i", "")).isdigit() and int(x["i"]) < len(scenes) and str(x.get("text") or "").strip(): scenes[int(x["i"])]["text"] = str(x["text"]).strip()
    for s in scenes: s.setdefault("overlays", []); s["sfx"] = []
    from engine import retrieval
    retrieval.ensure_targets(scenes, [brand["name"]])
    retrieval.validate_targets(scenes, [brand["name"]], _target_regenerator(brain, sys))
    words = sum(len(s["text"].split()) for s in scenes)
    hooks = (ideas_out or {}).get("hooks") or [{"id": "A", "text": scenes[0]["text"]}]
    return {"hooks": hooks, "scenes": scenes, "words": words, "seconds": round(words / 2.6), "format": "footage", "source": "brief"}


INFO_RULES = """Format: animated INFOGRAPHIC short (clean data-journalism look), 25-35 seconds, 65-90 words in total, 6-9 lines.
Retention formula:
- Line 1 = HOOK, max 9 words, spoken in under 3 s: a shocking number, a bold claim or a question. It must make the viewer need the next line. Never start with the brand or "Did you know".
- One line in the middle is a TWIST ("But...", "Here's the catch...") that changes how the viewer sees the story.
- The LAST line lands the payoff (why it matters, using only the facts, no new claims or benefits) AND loops: write it so it flows straight back into line 1 when the video replays (for example it ends on words that line 1 answers or continues). Do NOT write a "follow" line; a follow tag is added on screen automatically. Give the last line a normal visual.
- Every line is ONE complete sentence of 5-14 words (no trailing '...', no dangling 'how' or 'ask:'). Short sentences, everyday words. Use ONLY facts and numbers that appear in the story's facts list; never add a number, name or claim that is not there. Numbers as words are fine in the line; put digits in visuals.
Each line is one scene with a big animated visual. A scene is:
{"text": spoken line, "header": 1-3 WORD CAPS TITLE, "sub": short subtitle, "visual": [1-3 elements], "support": optional 1 element in the lower third}
Element types (copy the parameter shapes from the example exactly):
snake_strike (only for snakes), icon {name, size, x, y, color, accent, label, cross}, stat {text | to | range, label, size, y},
dotgrid {n, on, label, y}, donut {value, icon, y}, compare_table {cols, rows, y0, y1} (cells may cue words in other scenes with "sN:word"),
timeline {points:[{at 0-1, label, color, cue}], y}, map_us {card:{title, sub}} (ONLY for US places), flow {a:{icon,label}, b:{icon,label}},
stopwatch {x, y, size}, bar_compare {bars:[{label, value, color, cue}], y}, icon_row {items:[{icon,label,cue,color}], y}, source_card {source, title, y},
text {text, size, y, color}, end {}.
Icon names ONLY from: snake, pill, vial, fridge, shield, map_pin, stopwatch, test_tube, globe, backpack, dna, warning, dollar, hospital.
Colors ONLY: teal, pink, red, green, amber, ink, muted.
Every element has "cue": a word that appears EXACTLY in that scene's line (it appears when that word is spoken), or a number of seconds.
Charts (stat, donut, bar_compare, dotgrid) may ONLY show numbers that are in the facts; if a fact has no number, show it with icons, flow, icon_row, compare_table or timeline instead. Vary the visual types across scenes; at most 2 scenes may use plain icons only. Keep text inside visuals short (max 4 words). Never make a text element the only visual of a scene: to show something changing from X to Y use flow (a=X, b=Y); to contrast X and Y use compare_table or two icons."""


def script_infographic(brain, brand, research_out, ideas_out, note=None):
    import os as _os
    ex = json.load(open(_os.path.join(_os.path.dirname(_os.path.dirname(__file__)), "reel", "example_infographic.json")))
    example = [{k: v for k, v in sc.items()} for sc in ex["scenes"]]
    lines = json.load(open(_os.path.join(_os.path.dirname(_os.path.dirname(__file__)), "reel", "example_lines.json")))
    for sc, ln in zip(example, lines): sc["text"] = branded(ln, brand)
    sys = f"You are Quill, the scriptwriter for {brand['name']}. You write tight, surprising, 100% accurate infographic shorts that people watch to the end. {brand.get('rules', '')}"
    p = (f"Story: {json.dumps(research_out['picked'])}\nAngle: {ideas_out.get('angle')}\nHook ideas: {json.dumps(ideas_out['hooks'])}\n"
         + f"Channel: {brand['name']}, tagline '{brand.get('tagline', '')}'. Audience: {brand.get('audience') or 'general'}.\n"
         + INFO_RULES.replace("{brand}", brand["name"]) + "\n"
         + (f"Producer's note for this rewrite: {note}\n" if note else "")
         + "Worked example from another story (longer than you should write; copy its element formats, not its content):\n" + json.dumps(example) + "\n"
         + 'Return JSON: {"scenes":[...]}')
    best = None
    for attempt in range(3):   # Quill writes; a plain quality gate sends weak drafts back (cheap models drift)
        out = brain.ask_json(sys, p + (f"\nYour last draft was rejected: {'; '.join(best[1])}. Fix these." if best else ""), role="write", purpose="script", max_tokens=12000)
        scenes = out["scenes"] if isinstance(out, dict) else out   # some models return the bare list
        problems = info_problems(scenes)
        print(f"Quill draft {attempt + 1}: {len(scenes)} lines" + (f", problems: {problems}" if problems else ", passed the gate"))
        if best is None or len(problems) < len(best[1]): best = (scenes, problems)
        if not problems: break
    scenes = best[0]
    fixes = vera_fix(brain, brand, research_out, scenes)
    for f in fixes:
        ok = 0 <= int(f.get("i", -1)) < len(scenes) and f.get("fixed") and not line_problem(f["fixed"])
        if ok:
            orig = scenes[int(f["i"])]["text"]; m = re.match(r"\s*(but|here's the catch:?|the catch:?|yet|however),?\s", orig, re.I)
            fixed = f["fixed"] if not m or re.match(re.escape(m.group(1)), f["fixed"], re.I) else m.group(0).strip().rstrip(",") + ("" if m.group(1).lower() in ("but", "yet") else ",") + " " + f["fixed"][0].lower() + f["fixed"][1:]
            print("Vera fixed line", f["i"], ":", f.get("problem", "")); scenes[int(f["i"])]["text"] = fixed
    words = sum(len(s["text"].split()) for s in scenes)
    return {"hooks": ideas_out["hooks"], "scenes": scenes, "words": words, "seconds": round(words / 2.6), "format": "infographic", "vera_fixes": fixes}


def line_problem(text):
    t = text.strip(); words = len(t.split())
    if t.endswith("...") or t.endswith(":") or not re.search(r"[.?!]$", t): return "unfinished sentence"
    if re.search(r"\b(because|how|why|that|and|but|to|the|a|of)[.?!]?$", t, re.I): return "ends on a dangling word"
    if words > 16: return f"too long ({words} words)"
    return None


def info_problems(scenes):
    """Plain checks on a draft before anyone spends render time on it."""
    out = []
    if not isinstance(scenes, list) or not 6 <= len(scenes) <= 9: return [f"needs 6-9 lines, got {len(scenes) if isinstance(scenes, list) else 0}"]
    words = sum(len(str(s.get("text", "")).split()) for s in scenes)
    if not 60 <= words <= 95: out.append(f"{words} words in total (need 65-90)")
    for k, s in enumerate(scenes):
        lp = line_problem(str(s.get("text", "")))
        if lp: out.append(f"line {k + 1}: {lp}")
    if len(str(scenes[0].get("text", "")).split()) > 10: out.append("hook is longer than 9 words")
    if not any(re.match(r"\s*(but|here's the catch|the catch|yet|however)", str(s.get("text", "")), re.I) for s in scenes[2:-1]): out.append("no twist line in the middle")
    kinds = [tuple(sorted({e.get("type") for e in s.get("visual", []) if isinstance(e, dict)})) for s in scenes]
    if sum(1 for k in kinds if k in ((), ("icon",))) > 2: out.append("too many scenes are just one icon; use stat, bar_compare, flow, compare_table, icon_row, timeline")
    if len(set(kinds)) < 4: out.append("visuals are too samey; vary the element types")
    return out


def vera_fix(brain, brand, research_out, scenes):
    """Before you ever see the script: Vera checks every line against the verified facts and rewrites any line that adds a claim."""
    sys = f"You are Vera, the strict fact checker for {brand['name']}."
    p = (f"Story: {research_out['picked'].get('title', '')} (published by {research_out['picked'].get('source', '')})\n"
         f"Verified facts (the ONLY things we know): {json.dumps(research_out['picked'].get('facts', []))}\n"
         f"Script lines: {json.dumps({k: s['text'] for k, s in enumerate(scenes)})}\n"
         "Find every line that states something NOT in the facts (a new claim, benefit, comparison, number or exaggeration; rounding down like 'over two' for 2.6 is fine). "
         "For each, rewrite it so it only uses the facts, keeps a similar length and rhythm, and keeps any words that are cues (nouns and numbers). "
         "A fixed line must still do its job: line 0 is the hook, the 'But/catch' line stays a twist, and the LAST line stays the payoff that flows back into line 0 when the video loops. "
         "Use everyday words (no jargon like 'squamate' or 'phosphorylation' unless explained). Do not flag harmless framing words like 'just' or 'new'. "
         'Return JSON: {"lines":[{"i":<line index>,"problem":"short","fixed":"rewritten line"}]} (empty list if all lines are fine).')
    try:
        r = brain.ask_json(sys, p, role="factcheck", purpose="vera_fix")
        return [x for x in (r.get("lines", []) if isinstance(r, dict) else r) or [] if isinstance(x, dict)]
    except Exception as e: print("Vera check unavailable:", e); return []


def package(brain, brand, research_out, scenes):
    sys = f"You are Dash, the publisher for {brand['name']}."
    p = (f"Story: {json.dumps(research_out['picked'])}\nScript: {' '.join(s['text'] for s in scenes)}\n"
         'Write a YouTube Shorts title (under 70 chars, accurate, curiosity), a 2-3 sentence description, and 6 tags. '
         'Return JSON: {"title","description","tags":[]}')
    r = brain.ask_json(sys, p, role="write", purpose="package")
    srcs = "\n".join(f"{s['title']}: {s['url']}" for s in research_out.get("sources", [])[:3])
    r["description"] = r["description"].strip() + ("\n\nSources:\n" + srcs if srcs else "")
    r["settings"] = {"Platform": "YouTube Shorts", "AI-content label": "On (altered or synthetic content)", "Made for kids": "No", "Status": "Not posted (posting not set up)"}
    return r
