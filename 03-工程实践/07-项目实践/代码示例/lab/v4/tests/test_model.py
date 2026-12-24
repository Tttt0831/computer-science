"""模型的测试：手算的小例子；和纯 Python 参照版本逐段对比；换一个进程结果不变。"""
import os
import subprocess
import sys
import unittest

import numpy as np

from clf import config, data, model, reference

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class ToyExample(unittest.TestCase):
    """两类、两个字，概率可以手算。alpha = 1，只用单字，词表 {a, b}：
    x 类只有一段 "aab"：a 2 次、b 1 次   P(a|x) = 3/5   P(b|x) = 2/5
    y 类只有一段 "b"  ：b 1 次           P(a|y) = 1/3   P(b|y) = 2/3
    两类各一段，先验都是 1/2。"""

    def setUp(self):
        self.nb = model.NaiveBayes(ngram=[1], alpha=1).fit(["aab", "b"], ["x", "y"])

    def test_known_answer(self):
        want = [1 / 2 * 3 / 5 * 2 / 5, 1 / 2 * 1 / 3 * 2 / 3]
        np.testing.assert_allclose(np.exp(self.nb.scores("ab")), want)
        self.assertEqual(self.nb.predict("ab"), "x")

    def test_unseen_gram(self):
        """训练时没见过的字 c 也要算进去：分子是 alpha，分母和别的字一样。"""
        want = [1 / 2 * 1 / 5, 1 / 2 * 1 / 3]
        np.testing.assert_allclose(np.exp(self.nb.scores("c")), want)


class MatchesReference(unittest.TestCase):
    """在真实数据上和 reference.py 比：测试集每一段的分数和预测都要一样。"""

    @classmethod
    def setUpClass(cls):
        cfg = config.load(os.path.join(ROOT, "config.json"))
        rows, _ = data.load(cfg["data"])
        train, cls.test = data.split(rows, cfg["split"], cfg["seed"],
                                     cfg["test_ratio"])
        texts, labels = [r["text"] for r in train], [r["course"] for r in train]
        cls.fast = model.NaiveBayes(cfg["ngram"], cfg["alpha"]).fit(texts, labels)
        cls.slow = reference.NaiveBayes(cfg["ngram"], cfg["alpha"])
        cls.slow.fit(texts, labels)

    def test_same_scores(self):
        worst = 0.0
        for r in self.test:
            a = self.fast.scores(r["text"])
            b = np.array([self.slow.scores(r["text"])[c] for c in self.fast.labels])
            worst = max(worst, float(np.max(np.abs(a - b) / np.abs(b))))
        self.assertLess(worst, 1e-9, f"分数的最大相对误差 {worst:.1e}")

    def test_same_predictions(self):
        diff = sum(self.fast.predict(r["text"]) != self.slow.predict(r["text"])
                   for r in self.test)
        self.assertEqual(diff, 0, f"{len(self.test)} 段里有 {diff} 段预测不同")


class SameInEveryProcess(unittest.TestCase):
    """每个 Python 进程的字符串哈希都不一样（由 PYTHONHASHSEED 决定），
    集合和字典的遍历顺序也跟着变。换两个哈希种子各训练一次，模型指纹必须相同。"""

    CODE = ("from clf import config, data, model\n"
            "cfg = config.load('config.json')\n"
            "train, _ = data.split(data.load(cfg['data'])[0], 'chapter', 0)\n"
            "nb = model.NaiveBayes(cfg['ngram'], cfg['alpha'])\n"
            "nb.fit([r['text'] for r in train], [r['course'] for r in train])\n"
            "print(nb.fingerprint())")

    def test_fingerprint(self):
        prints = set()
        for seed in ("1", "2"):
            env = dict(os.environ, PYTHONHASHSEED=seed)
            out = subprocess.run([sys.executable, "-c", self.CODE], cwd=ROOT,
                                 env=env, capture_output=True, text=True).stdout
            prints.add(out.strip()[:12])
        both = " 和 ".join(sorted(prints))
        self.assertEqual(len(prints), 1, f"两个进程的模型指纹不同：{both}")


if __name__ == "__main__":
    unittest.main()
