"""制品的测试：存了再读，结果一模一样；文件被改过就拒绝加载。"""
import os
import shutil
import tempfile
import unittest

import numpy as np

from clf import artifact, model


class RoundTrip(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        texts = ["进程与线程", "页表和缓存", "张量的形状", "梯度下降"]
        self.nb = model.NaiveBayes([1, 2], 0.5, temperature=3)
        self.nb.fit(texts, ["os", "os", "dl", "dl"])
        self.out = os.path.join(self.dir, "art")
        artifact.save(self.nb, self.out, {"note": "测试"})

    def tearDown(self):
        shutil.rmtree(self.dir)

    def test_same_after_load(self):
        nb, man = artifact.load(self.out)
        self.assertEqual(nb.fingerprint(), self.nb.fingerprint())
        for text in ["线程的缓存", "张量梯度", "完全没见过的字"]:
            np.testing.assert_array_equal(nb.proba(text), self.nb.proba(text))
        self.assertEqual(man["note"], "测试")

    def test_tampered_file(self):
        path = os.path.join(self.out, "logp.npy")
        with open(path, "r+b") as f:
            f.seek(-1, os.SEEK_END)
            last = f.read(1)
            f.seek(-1, os.SEEK_END)
            f.write(bytes([last[0] ^ 1]))
        with self.assertRaises(ValueError):
            artifact.load(self.out)


if __name__ == "__main__":
    unittest.main()
