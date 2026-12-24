"""监控的测试：PSI 的数值；分布突然变了要报警，没变不报警。"""
import json
import math
import os
import shutil
import tempfile
import unittest

import monitor


class Psi(unittest.TestCase):
    def test_same_is_zero(self):
        p = {"a": 0.5, "b": 0.3, "c": 0.2}
        self.assertAlmostEqual(monitor.psi(p, p), 0.0)

    def test_known_value(self):
        """0.3·ln(0.8/0.5) + 0.3·ln(0.5/0.2) ≈ 0.416（平滑会让它差一点点）。"""
        want = 0.3 * math.log(0.8 / 0.5) + 0.3 * math.log(0.5 / 0.2)
        got = monitor.psi({"a": 0.8, "b": 0.2}, {"a": 0.5, "b": 0.5})
        self.assertAlmostEqual(got, want, places=2)

    def test_missing_class(self):
        got = monitor.psi({"a": 1.0}, {"a": 0.5, "b": 0.5})
        self.assertTrue(math.isfinite(got))


class Windows(unittest.TestCase):
    """两个窗口：第一个和基准一样（a、b 各半），第二个全是 a。"""

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        prof = {"classes": {"a": 0.5, "b": 0.5}, "conf_mean": 0.5}
        path = os.path.join(self.dir, "manifest.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"profile": prof}, f)
        rec = lambda c: {"status": 200, "course": c, "confidence": 0.5, "ms": 1.0}
        recs = [rec("ab"[i % 2]) for i in range(100)]
        recs += [rec("a") for _ in range(100)]
        self.log = os.path.join(self.dir, "log.jsonl")
        with open(self.log, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in recs)

    def tearDown(self):
        shutil.rmtree(self.dir)

    def test_alert_only_on_shift(self):
        _, wins = monitor.check(self.log, self.dir)
        self.assertEqual([w["alerts"] for w in wins], [[], ["PSI"]])


if __name__ == "__main__":
    unittest.main()
