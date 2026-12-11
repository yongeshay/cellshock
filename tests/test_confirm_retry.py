"""check_clip: a reply that cannot be parsed (no JSON, or a per-frame list missing or short) is asked once more with FORMAT_LINE appended; the second
failure is the same error as before. API errors keep their one retry and are not parse retries. Stand-in vision, no network."""
import json, os, sys, unittest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from engine import confirm as CF  # noqa: E402
from tests.test_watermark import frame  # noqa: E402

TARGET, SUBJECT = "red thing", "thing"
GOOD_LOOK = json.dumps({"frames": [{"things": ["red thing"], "seen": "a red thing", "watermark": None}] * 3, "watermark_present": False,
                        "watermark_confidence": 0.02, "watermark_what": ""})
GOOD_JUDGE = json.dumps({"frames": [{"subject_visible": "clearly", "score": 0.9}] * 3})


class Stand(object):
    """look() and judge() answer from queues of replies (an Exception in a queue is raised). Every prompt is recorded."""
    def __init__(self, looks, judges):
        self.looks_q, self.judges_q = list(looks), list(judges); self.looks, self.judges = [], []
        self.last = {"look": "stand", "judge": "stand"}
    def available(self): return True
    def _next(self, q):
        r = q.pop(0) if len(q) > 1 else q[0]
        if isinstance(r, Exception): raise r
        return r
    def look(self, prompt, images): self.looks.append(prompt); return self._next(self.looks_q)
    def judge(self, prompt): self.judges.append(prompt); return self._next(self.judges_q)


def frames(): return [frame(None) for _ in range(3)]


class ParseRetry(unittest.TestCase):
    def setUp(self): self._w = CF.RETRY_WAIT; CF.RETRY_WAIT = 0
    def tearDown(self): CF.RETRY_WAIT = self._w

    def test_image_bad_then_good_is_success_with_two_calls(self):
        s = Stand(["not json", GOOD_LOOK], [GOOD_JUDGE])
        r = CF.check_clip(s, frames(), TARGET, SUBJECT)
        self.assertNotIn("error", r); self.assertEqual(r["action"], "ok"); self.assertEqual(len(s.looks), 2); self.assertEqual(len(s.judges), 1)
        self.assertNotIn(CF.FORMAT_LINE, s.looks[0]); self.assertTrue(s.looks[1].endswith(" " + CF.FORMAT_LINE))
        self.assertTrue(s.looks[1].startswith(s.looks[0]))

    def test_image_short_frame_list_counts_as_unparsed(self):
        short = json.dumps({"frames": [{"things": ["red thing"], "seen": "x", "watermark": None}]})
        s = Stand([short, GOOD_LOOK], [GOOD_JUDGE])
        r = CF.check_clip(s, frames(), TARGET, SUBJECT)
        self.assertNotIn("error", r); self.assertEqual(len(s.looks), 2)

    def test_image_bad_twice_gives_the_same_error_with_two_calls(self):
        s = Stand(["not json", "still not json"], [GOOD_JUDGE])
        r = CF.check_clip(s, frames(), TARGET, SUBJECT)
        self.assertEqual(r, {"error": "reply had no JSON object: still not json", "action": "ok"}); self.assertEqual(len(s.looks), 2); self.assertEqual(len(s.judges), 0)
        short = json.dumps({"frames": [{"things": [], "seen": "x", "watermark": None}]})
        s = Stand([short, short], [GOOD_JUDGE])
        self.assertEqual(CF.check_clip(s, frames(), TARGET, SUBJECT), {"error": "no per-frame description in reply", "action": "ok"}); self.assertEqual(len(s.looks), 2)

    def test_image_good_first_is_one_call(self):
        s = Stand([GOOD_LOOK], [GOOD_JUDGE])
        r = CF.check_clip(s, frames(), TARGET, SUBJECT)
        self.assertNotIn("error", r); self.assertEqual(len(s.looks), 1); self.assertNotIn(CF.FORMAT_LINE, s.looks[0])

    def test_judge_bad_then_good_is_success_with_two_calls(self):
        s = Stand([GOOD_LOOK], ["garbage", GOOD_JUDGE])
        r = CF.check_clip(s, frames(), TARGET, SUBJECT)
        self.assertNotIn("error", r); self.assertEqual(r["subject"], "ok"); self.assertEqual(len(s.looks), 1); self.assertEqual(len(s.judges), 2)
        self.assertNotIn(CF.FORMAT_LINE, s.judges[0]); self.assertTrue(s.judges[1].endswith(" " + CF.FORMAT_LINE))

    def test_judge_bad_twice_gives_the_same_error_with_two_calls(self):
        s = Stand([GOOD_LOOK], ['{"frames": []}', '{"frames": []}'])
        r = CF.check_clip(s, frames(), TARGET, SUBJECT)
        self.assertEqual(r, {"error": "no per-frame verdict in reply", "action": "ok"}); self.assertEqual(len(s.judges), 2); self.assertEqual(len(s.looks), 1)

    def test_judge_good_first_is_one_call(self):
        s = Stand([GOOD_LOOK], [GOOD_JUDGE])
        CF.check_clip(s, frames(), TARGET, SUBJECT); self.assertEqual(len(s.judges), 1); self.assertNotIn(CF.FORMAT_LINE, s.judges[0])

    def test_api_error_is_not_a_parse_retry(self):
        s = Stand([RuntimeError("quota")], [GOOD_JUDGE])
        r = CF.check_clip(s, frames(), TARGET, SUBJECT)
        self.assertIn("quota", r["error"]); self.assertEqual(r["action"], "ok")
        self.assertEqual(len(s.looks), 2); self.assertFalse(any(CF.FORMAT_LINE in p for p in s.looks))

    def test_judge_api_error_is_retried_once_only_as_before(self):
        s = Stand([GOOD_LOOK], [RuntimeError("judge down")])
        r = CF.check_clip(s, frames(), TARGET, SUBJECT)
        self.assertIn("judge down", r["error"]); self.assertEqual(len(s.judges), 2); self.assertEqual(len(s.looks), 1)


if __name__ == "__main__":
    unittest.main()
