"""Spoken-text fixes applied right before text-to-speech (captions keep the original wording).
Add a rule here whenever a voice says something oddly."""
import re

RULES = [
    (r"\bU\.S\.A\.", "USA"), (r"\bU\.S\.", "US"), (r"\bU\.K\.", "UK"), (r"\bE\.U\.", "EU"), (r"\bU\.N\.", "UN"),
    (r"\be\.g\.", "for example"), (r"\bi\.e\.", "that is"), (r"\bvs\.", "versus"), (r"\betc\.", "et cetera"),
    (r"\bDr\.", "Doctor"), (r"\bProf\.", "Professor"), (r"\bapprox\.", "about"),
    (r"(\d)\s?%", r"\1 percent"), (r"~\s?(\d)", r"about \1"), (r"&", " and "),
]


def speakable(text):
    for pat, rep in RULES:
        text = re.sub(pat, rep, text)
    return re.sub(r"\s{2,}", " ", text).strip()
