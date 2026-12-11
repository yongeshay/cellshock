"""Free news gathering for brains without web search: read RSS feeds, then fetch the picked article's text."""
import datetime, email.utils, html, re, urllib.request
import xml.etree.ElementTree as ET

UA = {"User-Agent": "Mozilla/5.0 (Studio research bot)"}


def _get(url, timeout=30):
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout).read()


def _date(s):
    try: return email.utils.parsedate_to_datetime(s).date()
    except Exception:
        try: return datetime.date.fromisoformat(s[:10])
        except Exception: return None


def items(feeds, days=21, limit=60):
    out, cutoff = [], datetime.date.today() - datetime.timedelta(days=days)
    for f in feeds:
        try: root = ET.fromstring(_get(f))
        except Exception as e: print("feed failed", f, e); continue
        for it in root.iter():
            tag = it.tag.split("}")[-1]
            if tag not in ("item", "entry"): continue
            g = lambda name: next((c for c in it if c.tag.split("}")[-1] == name), None)
            title = (g("title").text or "").strip() if g("title") is not None else ""
            link = g("link"); link = (link.get("href") or link.text or "").strip() if link is not None else ""
            d = g("pubDate") if g("pubDate") is not None else (g("published") if g("published") is not None else g("updated"))
            dt = _date(d.text) if d is not None and d.text else None
            desc = g("description") if g("description") is not None else g("summary")
            summary = re.sub(r"<[^>]+>", " ", html.unescape(desc.text or "")) if desc is not None else ""
            if title and (dt is None or dt >= cutoff):
                out.append({"title": title, "url": link, "date": str(dt or ""), "summary": re.sub(r"\s+", " ", summary).strip()[:500], "feed": f})
    out.sort(key=lambda x: x["date"], reverse=True)
    return out[:limit]


def article_text(url, max_chars=12000):
    """Article body text. Some news sites block cloud servers, so fall back to a free reader service."""
    text = _direct_text(url, max_chars)
    if len(text) >= 800: return text
    try:
        r = _get("https://r.jina.ai/" + url).decode("utf-8", "ignore")
        body = r.split("Markdown Content:", 1)[-1]
        body = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", body); body = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", body)
        paras = [p.strip() for p in body.split("\n") if len(p.strip()) > 120]   # keep real paragraphs, drop menus
        alt = re.sub(r"\s+", " ", " ".join(paras)).strip()[:max_chars]
        return alt if len(alt) > len(text) else text
    except Exception as e:
        print("reader fallback failed:", e); return text


def _direct_text(url, max_chars):
    try: raw = _get(url).decode("utf-8", "ignore")
    except Exception as e: return f"(could not fetch: {e})"
    raw = re.sub(r"(?is)<(script|style|nav|header|footer|aside)[^>]*>.*?</\1>", " ", raw)
    paras = re.findall(r"(?is)<p[^>]*>(.*?)</p>", raw)
    text = " ".join(re.sub(r"<[^>]+>", "", html.unescape(p)) for p in paras)
    return re.sub(r"\s+", " ", text).strip()[:max_chars]
