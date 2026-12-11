"""Niche selection for the autonomous loop.  python -m engine.autoloop.niches [--n 5] [--per-tag 4] [--no-llm]

niches():
  1. niches.txt at the repo root wins: one niche per line, `name; tag1, tag2, tag3` (hashtags optional, "#" optional, blank lines and lines starting with "#" ignored).
  2. otherwise 5 candidates are DERIVED. Seeds are the 8 Play Store consumer categories (platforms.PLAYSTORE_CATEGORIES). For each category we list recent YouTube Shorts for
     its keyword (plus one broad "#shorts" listing whose items are routed to a category by keyword match), take the tags of those Shorts, then take the tag pages of the
     top tags on TikTok (tags + music) and Instagram (related tags, when available). Clustering decision: DETERMINISTIC by construction (a tag belongs to the category whose
     seed search produced it, the broad listing is routed by keyword match), then ONE Haiku classify call (role="classify", metered by the budget ledger) picks the 5 best
     candidates and names each with 3-5 hashtags from the collected ones. If the call fails, returns nothing, the budget is exhausted, or --no-llm: the fallback takes the top 5 Play Store categories by installs with their fixed seed hashtags
     (always 5 candidates; score 0 when no platform returned samples). TikTok and Instagram are also queried directly from the seed hashtags, independent of YouTube. The reason is recorded under "classify" in niches.json.
  3. every candidate gets a niche report (sampled from its hashtags on all three platforms) and a score; candidates are ranked by score.

Score = median over sampled reels of (views per hour since upload) / max(creator followers, 1000)  ("velocity normalised to creator size"; unknown followers count as 1000).
Estimated audience = sum of the distinct sampled creators' followers + the Play Store installs proxy of the matching category.
Posting velocity = per platform, sampled posts / days between the oldest and newest sampled upload (span floored at 6 hours), summed over platforms.
Listings are metadata only: they are NOT video fetches and do not touch the fetch caps in budget.py. A failing platform never aborts: its status is recorded (platform_status)."""
import argparse, collections, contextlib, json, math, os, re, statistics, time

from engine.autoloop import platforms as P
from engine.autoloop import budget as B

ROOT = B.ROOT
NICHES_TXT = os.path.join(ROOT, "niches.txt")
OUT_DIR = os.path.join(ROOT, "data", "autoloop")
FOLLOWER_FLOOR = 1000
SPAN_FLOOR_DAYS = 0.25
APIFY_SEED_RESULTS = 5      # derivation: Apify is used for 1 seed hashtag per category per platform, 5 results (8 x 2 x 5 = 80 results max)
APIFY_REPORT_TAGS = 2       # niche reports: with Apify on, only the first 2 hashtags of a niche are sampled on TikTok/Instagram (4 results each)
GENERIC_TAGS = {"shorts", "short", "youtubeshorts", "youtube", "fyp", "foryou", "foryoupage", "viral", "trending", "trend", "reels", "reel", "instagram", "tiktok", "explore", "video",
                "fypシ", "fy", "xyzbca", "like", "follow", "subscribe", "new", "ytshorts", "instagood", "love"}


SEED_TAGS = {"health & fitness": ["fitness", "workout"], "food & drink": ["mealprep", "recipe"], "personal finance": ["personalfinance", "budgeting"],
             "education / language learning": ["learnenglish", "languagelearning"], "productivity": ["productivity", "studytips"], "pets": ["dogs", "cats"],
             "parenting": ["parenting", "momlife"], "beauty": ["skincare", "makeup"]}


def seed_tags(category, keyword=None):
    """Fixed seed hashtags of a Play Store category; for an unknown category the first two words (4+ letters) of its keyword."""
    if category in SEED_TAGS: return list(SEED_TAGS[category])
    words = [clean_tag(w) for w in re.findall(r"[A-Za-z]{4,}", str(keyword or category))]
    return list(dict.fromkeys(w for w in words if w))[:2] or [clean_tag(category) or "shorts"]


def _apify_on(plat):
    f = getattr(plat, "apify_enabled", None)
    return bool(f and f())


def slugify(s): return re.sub(r"[^a-z0-9]+", "-", str(s).lower()).strip("-") or "niche"


def clean_tag(t): return re.sub(r"[^\w]", "", str(t or "").lstrip("#").lower())


# ---------- niches.txt
def parse_niches_txt(path=None):
    """[{"name","hashtags"}] from niches.txt; [] when the file is missing or empty. With no hashtags given, the name itself (spaces removed) is the one hashtag."""
    path = path or NICHES_TXT
    try: lines = open(path, encoding="utf-8").read().splitlines()
    except OSError: return []
    out = []
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#"): continue
        name, _, rest = line.partition(";")
        name = name.strip()
        if not name: continue
        tags = []
        for t in re.split(r"[,\s]+", rest.strip()):
            t = clean_tag(t)
            if t and t not in tags: tags.append(t)
        out.append({"name": name, "hashtags": tags or [clean_tag(name)]})
    return out


# ---------- scoring maths (pure)
def views_per_hour(item, now):
    if item.get("views") is None or not item.get("upload_ts"): return None
    return item["views"] / max((now - item["upload_ts"]) / 3600.0, 1.0)   # age floored at 1 h so a minutes-old post can't explode the ratio


def item_score(item, now):
    v = views_per_hour(item, now)
    return None if v is None else v / max(item.get("followers") or 0, FOLLOWER_FLOOR)


def niche_score(items, now):
    """Median of item_score over the items that have views and an upload time; 0.0 with none."""
    s = [x for x in (item_score(i, now) for i in items) if x is not None]
    return statistics.median(s) if s else 0.0


def posting_velocity(items):
    """{"posts_per_day","by_platform"}: per platform count / max(span of upload times in days, 0.25), summed."""
    by = {}
    for pl in sorted({i["platform"] for i in items}):
        ts = [i["upload_ts"] for i in items if i["platform"] == pl and i.get("upload_ts")]
        if len(ts) >= 2: by[pl] = round(len(ts) / max((max(ts) - min(ts)) / 86400.0, SPAN_FLOOR_DAYS), 3)
    return {"posts_per_day": round(sum(by.values()), 3), "by_platform": by}


def creators(items):
    """{(platform, id or name): followers or None} (largest known follower count per creator)."""
    out = {}
    for i in items:
        k = (i["platform"], i.get("uploader_id") or i.get("uploader"))
        if not k[1]: continue
        f = i.get("followers")
        out[k] = max(f, out.get(k) or 0) if f is not None else out.get(k)
    return out


def competition(items):
    c = creators(items); f = [v for v in c.values() if v is not None]
    return {"distinct_creators": len(c), "median_followers": statistics.median(f) if f else None}


def sample_reels(items, now, k=10):
    rows = []
    for i in items:
        s = item_score(i, now)
        if s is None: continue
        rows.append({"url": i.get("url"), "platform": i["platform"], "views": i.get("views"), "followers": i.get("followers"),
                     "velocity": round(views_per_hour(i, now), 3), "score": round(s, 5), "title": (i.get("title") or "")[:120]})
    rows.sort(key=lambda r: r["score"], reverse=True)
    return rows[:k]


def dedupe(items):
    seen, out = set(), []
    for i in items:
        k = (i["platform"], i["id"])
        if k not in seen: seen.add(k); out.append(i)
    return out


# ---------- status bookkeeping (a failing platform never aborts)
class StatusLog:
    def __init__(self): self.by = {}

    def add(self, st):
        d = self.by.setdefault(st["platform"], {"ok": False, "calls": 0, "ok_calls": 0, "count": 0, "reasons": []})
        d["calls"] += 1; d["count"] += st.get("count", 0)
        if st.get("cap"): d["cap_hit"] = True; d.setdefault("status", "cap")
        if st.get("ok"): d["ok_calls"] += 1; d["ok"] = True; d.pop("status", None)
        if st.get("reason") and st["reason"] not in d["reasons"] and len(d["reasons"]) < 5: d["reasons"].append(st["reason"])

    def call(self, fn, *a):
        try: items, st = fn(*a)
        except Exception as e: items, st = [], P._status(getattr(fn, "__name__", "?").split("_")[0], False, f"unexpected error: {str(e)[:200]}")
        self.add(st); return items, st

    def as_dict(self): return self.by


# ---------- reports
def build_report(name, hashtags, status, per_tag=4, playstore=None, category=None, source="derived", plat=P, now=None, fallback=False):
    """Samples each hashtag on YouTube, TikTok and Instagram (metadata only) and builds the niche report."""
    now = now or time.time(); items, music = [], collections.Counter()
    apify = _apify_on(plat)
    for k, t in enumerate(hashtags):
        for fn in (plat.youtube_shorts, plat.tiktok_tag, plat.instagram_tag):
            if apify and fn is not plat.youtube_shorts and k >= APIFY_REPORT_TAGS: continue   # bound the paid Apify results per niche
            got, _ = status.call(fn, t, per_tag); items += got
    items = dedupe(items)
    cov = {p: sum(1 for i in items if i["platform"] == p) for p in ("youtube", "tiktok", "instagram")}
    partial = sum(1 for i in items if i.get("metadata_partial"))
    note = "; ".join([f"{p}: no samples" for p, k in cov.items() if not k] + ([f"{partial} samples metadata_partial"] if partial else [])) or "all platforms sampled"
    for i in items:
        m = i.get("music")
        if m and (m.get("title") or m.get("artist")): music[(m.get("title"), m.get("artist"))] += 1
    comp = competition(items)
    followers = sum(v for v in creators(items).values() if v)
    installs = int(((playstore or {}).get(category) or {}).get("installs") or 0) if category else 0
    return {"slug": slugify(name), "name": name, "hashtags": hashtags, "source": source, "category": category, "generated_at": int(now),
            "audience": {"creator_followers_sum": followers, "playstore_installs_proxy": installs, "estimated_total": followers + installs},
            "posting_velocity": posting_velocity(items), "competition": comp, "sample_count": len(items),
            "top_music": [{"title": t, "artist": a, "uses": n} for (t, a), n in music.most_common(5)],
            "samples": sample_reels(items, now, 10), "score": round(niche_score(items, now), 6),
            "platform_coverage": cov, "coverage_note": note, "fallback": bool(fallback)}


def rank(reports): return sorted(reports, key=lambda r: r["score"], reverse=True)


# ---------- derivation
def _generic(t): return t in GENERIC_TAGS or len(t) < 3 or t.isdigit()


def _route(item, cats):
    """Category by keyword match of the item's tags/title against each category's seed words; None when nothing matches."""
    text = " ".join(item.get("tags") or []) + " " + (item.get("title") or "")
    text = text.lower(); best, bn = None, 0
    for c, kw in cats.items():
        n = sum(1 for w in re.findall(r"[a-z]{3,}", (c + " " + kw).lower()) if w not in ("and", "the") and w in text)
        if n > bn: best, bn = c, n
    return best


def collect(status, cats, playstore_n, seed_n=6, plat=P):
    """{category: {"tags": Counter, "titles": [...], "music": Counter}} from the seed listings."""
    data = {c: {"tags": collections.Counter(), "titles": [], "music": collections.Counter()} for c in cats}
    def feed(c, items):
        for i in items:
            for t in i.get("tags") or []:
                t = clean_tag(t)
                if t and not _generic(t): data[c]["tags"][t] += 1
            for t in _hashtags_in(i.get("title")):
                if not _generic(t): data[c]["tags"][t] += 1
            if i.get("title") and len(data[c]["titles"]) < 8: data[c]["titles"].append(i["title"][:100])
            m = i.get("music")
            if m and m.get("title"): data[c]["music"][m["title"]] += 1
    broad, _ = status.call(plat.youtube_shorts, "#shorts", seed_n * 2)
    for i in broad:
        c = _route(i, cats)
        if c: feed(c, [i])
    for c, kw in cats.items():
        got, _ = status.call(plat.youtube_shorts, "search:" + kw, seed_n); feed(c, got)
        seeds = seed_tags(c, kw)
        apify = _apify_on(plat)
        n_seed = 1 if apify else 2   # Apify (paid): 1 seed hashtag per category per platform, APIFY_SEED_RESULTS results
        for t in seeds[:n_seed]:   # TikTok and Instagram are queried directly from the fixed seeds, whatever YouTube returned
            tt, _ = status.call(plat.tiktok_tag, t, APIFY_SEED_RESULTS if apify else 4); feed(c, tt)
        for t in seeds[:n_seed]:
            ig, st = status.call(plat.instagram_tag, t, APIFY_SEED_RESULTS if apify else 4); feed(c, ig)
            for r in st.get("related_tags") or []:
                r = clean_tag(r)
                if r and not _generic(r): data[c]["tags"][r] += 1
        seeded = set(seeds[:2])
        for t, _n in [] if apify else [x for x in data[c]["tags"].most_common(4) if x[0] not in seeded][:2]:   # plus the top collected tags (not with paid Apify)
            tt, _ = status.call(plat.tiktok_tag, t, 4); feed(c, tt)
    return data


def _hashtags_in(text): return [t.lower() for t in re.findall(r"#(\w+)", text or "")]


def deterministic_pick(data, playstore, n=5):
    ranked = sorted(data, key=lambda c: (len(data[c]["tags"]), (playstore.get(c) or {}).get("installs", 0)), reverse=True)
    out = []
    for c in ranked:
        tags = [t for t, _ in data[c]["tags"].most_common(5)]
        if len(tags) >= 3: out.append({"name": c, "category": c, "hashtags": tags})
        if len(out) == n: break
    return out


def fallback_pick(data, playstore, cats, n=5, exclude=()):
    """Never-empty fallback: the top n Play Store categories by installs (categories without installs after, in seed order), each with its seed hashtags
    topped up with the most frequent collected non-generic tags to at most 5."""
    order = list(cats)
    ranked = sorted([c for c in order if c not in exclude], key=lambda c: (-int((playstore or {}).get(c, {}).get("installs") or 0), order.index(c)))
    for c in P.PLAYSTORE_CATEGORIES:   # pad from the default categories when fewer than n are known
        if len(ranked) >= n: break
        if c not in ranked and c not in exclude and c not in order: ranked.append(c)
    out = []
    for c in ranked[:n]:
        tags = seed_tags(c, cats.get(c))
        for t, _ in (data.get(c) or {"tags": collections.Counter()})["tags"].most_common(8):
            if len(tags) >= 5: break
            if t not in tags: tags.append(t)
        out.append({"name": c, "category": c, "hashtags": tags, "fallback": True})
    return out


CLASSIFY_SYSTEM = ("You pick short-form video niches. You get, per consumer category, the hashtags and sample titles collected from recent YouTube Shorts, TikTok and Instagram. "
                   "Choose the N most promising distinct niches (a niche is narrower than a category when the tags show a clear sub-theme). Each: a short name, the category it comes from "
                   "(exactly one of the given category keys), and 3 to 5 hashtags chosen ONLY from that category's collected hashtags (lowercase, no #). "
                   'Reply as JSON: {"niches":[{"name":"","category":"","hashtags":[""]}]}')


def default_classifier(ledger):
    """A classify(system, prompt) -> dict that goes through Claude (role classify = Haiku) behind the budget ledger."""
    def classify(system, prompt):
        from engine.providers import get
        brain = get("brain", {"provider": "claude"}, None)
        return ledger.metered(lambda: brain.ask_json(system, prompt, role="classify", purpose="autoloop_niches", max_tokens=1500))
    return classify


def llm_pick(data, n, classify):
    summary = {c: {"hashtags": [t for t, _ in d["tags"].most_common(15)], "titles": d["titles"][:4]} for c, d in data.items() if d["tags"]}
    r = classify(CLASSIFY_SYSTEM, f"N = {n}\n" + json.dumps(summary, ensure_ascii=False))
    out = []
    for x in (r or {}).get("niches") or []:
        c = x.get("category")
        if c not in data: continue
        tags = []
        for t in x.get("hashtags") or []:
            t = clean_tag(t)
            if t and t not in tags: tags.append(t)
        for t, _ in data[c]["tags"].most_common(8):   # top up to at least 3 from collected tags
            if len(tags) >= 3: break
            if t not in tags: tags.append(t)
        if len(tags) >= 3 and all(o["name"] != x.get("name") for o in out): out.append({"name": str(x.get("name") or c), "category": c, "hashtags": tags[:5]})
    return out[:n]


def derive(status, playstore, n=5, per_seed=6, classify=None, plat=P):
    """-> (candidates [{"name","category","hashtags"}], classify_info). classify None = deterministic only."""
    cats = {c: (v.get("keyword") if isinstance(v, dict) else v) for c, v in (playstore or {}).items()} or dict(P.PLAYSTORE_CATEGORIES)
    data = collect(status, cats, per_seed, per_seed, plat)
    info = {"used": False, "reason": "deterministic (no classifier)"}
    picks = []
    if classify:
        try: picks = llm_pick(data, n, classify); info = {"used": bool(picks), "reason": None if picks else "classifier returned no usable niches"}
        except B.BudgetExceeded as e: info = {"used": False, "reason": f"budget: {e}"}
        except (Exception, SystemExit) as e: info = {"used": False, "reason": f"classifier failed: {str(e)[:200]}"}
    if len(picks) < n:   # classifier missing/failed/short: deterministic Play Store fallback, so there are always n candidates
        picks += fallback_pick(data, playstore or {}, cats, n - len(picks), exclude={p["category"] for p in picks})
        info = {**info, "fallback": "top Play Store categories by installs with seed hashtags"}
    return picks[:n], info


# ---------- entry point
def niches(n=5, per_tag=4, per_seed=6, out_dir=None, niches_path=None, classify="default", ledger=None, plat=P, write=True, now=None, scan_playstore=True):
    """Builds, ranks and writes the niche reports. classify: "default" (Claude Haiku via the ledger), None (deterministic), or a callable(system, prompt) -> dict.
    Returns the niches.json dict: {"generated_at","source","niches":[ranked reports],"platform_status","playstore","playstore_status","classify"}."""
    out_dir = out_dir or OUT_DIR; ledger = ledger or B.Ledger(os.path.join(out_dir, "ledger.json"))
    with (plat.apify_session(ledger) if hasattr(plat, "apify_session") else contextlib.nullcontext()):
        now = now or time.time(); status = StatusLog()
        playstore, ps_status = {}, None
        if scan_playstore:
            playstore, ps_status = plat.playstore_scan_status()
        given = parse_niches_txt(niches_path)
        info = {"used": False, "reason": "niches.txt" if given else None}
        if given:
            source, cands = "niches.txt", [{**g, "category": _match_category(g["name"], playstore)} for g in given]
        else:
            source = "derived"
            clf = default_classifier(ledger) if classify == "default" else classify
            cands, info = derive(status, playstore, n, per_seed, clf, plat)
        reports = [build_report(c["name"], c["hashtags"], status, per_tag, playstore, c.get("category"), source, plat, now, c.get("fallback", False)) for c in cands]
        ranked = rank(reports)
        doc = {"generated_at": int(now), "source": source, "niches": ranked, "platform_status": status.as_dict(), "playstore": playstore, "playstore_status": ps_status, "classify": info}
        doc["apify"] = plat.apify_stats() if hasattr(plat, "apify_stats") else None   # estimated Apify spend/results of this phase
        if write:
            os.makedirs(os.path.join(out_dir, "niches"), exist_ok=True)
            for r in ranked: _dump(os.path.join(out_dir, "niches", r["slug"] + ".json"), r)
            _dump(os.path.join(out_dir, "niches.json"), doc)
    return doc


def _match_category(name, playstore):
    n = name.lower()
    for c, v in (playstore or {}).items():
        words = re.findall(r"[a-z]{4,}", (c + " " + str((v or {}).get("keyword") or "")).lower())
        if any(w in n for w in words): return c
    return None


def _dump(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as fh: json.dump(obj, fh, indent=1, ensure_ascii=False)
    os.replace(tmp, path)


def table(doc):
    rows = [f"{'#':>2}  {'score':>9}  {'posts/day':>9}  {'creators':>8}  {'med.fol':>9}  {'audience':>11}  niche  [hashtags]"]
    for k, r in enumerate(doc["niches"], 1):
        mf = r["competition"]["median_followers"]
        rows.append(f"{k:>2}  {r['score']:>9.4f}  {r['posting_velocity']['posts_per_day']:>9.2f}  {r['competition']['distinct_creators']:>8}  "
                    f"{('-' if mf is None else int(mf)):>9}  {r['audience']['estimated_total']:>11}  {r['name']}  {' '.join('#' + t for t in r['hashtags'])}")
    for p, d in sorted(doc["platform_status"].items()):
        rows.append(f"platform {p}: {'ok' if d['ok'] else 'FAILED'} ({d['ok_calls']}/{d['calls']} calls, {d['count']} items)" + (f"  {d['reasons'][0]}" if d["reasons"] else ""))
    ps = doc.get("playstore_status")
    if ps: rows.append(f"playstore: {'ok' if ps['ok'] else 'FAILED'} ({ps['count']} categories)" + (f"  {ps['reason']}" if ps["reason"] else ""))
    rows.append(f"classify: {doc['classify']}")
    return "\n".join(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Pick and rank niches for the autonomous loop; writes data/autoloop/niches.json and niches/<slug>.json")
    ap.add_argument("--n", type=int, default=5); ap.add_argument("--per-tag", type=int, default=4, help="reels sampled per hashtag per platform")
    ap.add_argument("--per-seed", type=int, default=6); ap.add_argument("--no-llm", action="store_true", help="deterministic clustering only")
    ap.add_argument("--out", default=None); ap.add_argument("--niches-file", default=None); ap.add_argument("--no-playstore", action="store_true")
    a = ap.parse_args(argv)
    doc = niches(a.n, a.per_tag, a.per_seed, a.out, a.niches_file, None if a.no_llm else "default", scan_playstore=not a.no_playstore)
    print(table(doc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
