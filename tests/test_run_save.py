"""Run.save() is atomic. Run: python -m unittest discover -s tests"""
import json, os, shutil, sys, tempfile, unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from engine import pipeline  # noqa: E402


class AtomicSave(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(); self.old = (pipeline.RUNS, pipeline.WORK)
        pipeline.RUNS, pipeline.WORK = os.path.join(self.tmp, "runs"), os.path.join(self.tmp, "work")
        self.run = pipeline.Run("run-960", create=True); self.run.event("you", "first"); self.before = open(self.run.path).read()

    def tearDown(self):
        pipeline.RUNS, pipeline.WORK = self.old; shutil.rmtree(self.tmp)

    def test_serialization_error_leaves_the_previous_file_intact(self):
        self.run.d["retrieval"] = {"0": {"bad": object()}}                 # cannot be written as JSON
        with self.assertRaises(TypeError): self.run.save()
        self.assertEqual(open(self.run.path).read(), self.before)          # byte for byte what was there
        self.assertEqual(json.load(open(self.run.path))["id"], "run-960")  # and still readable
        self.assertEqual(os.listdir(self.run.dir), ["run.json"])           # no temp file left behind

    def test_failure_path_of_a_stage_keeps_the_file_readable(self):
        self.run.d["x"] = {1, 2, 3}                                        # a set: not JSON
        with self.assertRaises(TypeError): self.run.stage("render", "failed")
        self.assertEqual(json.load(open(self.run.path))["events"][-1]["msg"], "first")

    def test_numpy_scalars_are_written_as_plain_values(self):
        import numpy as np
        self.run.d["n"] = {"flag": np.bool_(True), "score": np.float32(0.25), "count": np.int64(3)}
        self.run.save()
        self.assertEqual(json.load(open(self.run.path))["n"], {"flag": True, "score": 0.25, "count": 3})

    def test_good_save_replaces_the_file(self):
        self.run.event("you", "second")
        self.assertEqual([e["msg"] for e in json.load(open(self.run.path))["events"]][-2:], ["first", "second"])
        self.assertEqual(os.listdir(self.run.dir), ["run.json"])


if __name__ == "__main__":
    unittest.main()
