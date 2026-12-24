"""字的 n-gram + 多项式朴素贝叶斯，参数用 NumPy 数组存。
算的和 reference.py（v2 的纯 Python 版本）完全一样，tests/ 里的测试保证这一点。
参数全是数组和列表，下一步可以原样存盘，在别的进程里读回来。"""
import hashlib
import json

import numpy as np


def grams(text, ns):
    t = " ".join(text.split())
    return [t[i:i + n] for n in ns for i in range(len(t) - n + 1)]


class NaiveBayes:
    def __init__(self, ngram=(1, 2), alpha=0.1):
        self.ngram, self.alpha = tuple(ngram), float(alpha)

    def fit(self, texts, labels):
        self.labels = sorted(set(labels))
        docs = [grams(t, self.ngram) for t in texts]
        self.vocab = sorted({g for d in docs for g in d})
        self.index = {g: j for j, g in enumerate(self.vocab)}
        lab = {c: i for i, c in enumerate(self.labels)}
        C, V = len(self.labels), len(self.vocab)
        rows = np.repeat([lab[y] for y in labels], [len(d) for d in docs])
        cols = np.array([self.index[g] for d in docs for g in d], dtype=np.int64)
        counts = np.bincount(rows * V + cols, minlength=C * V).reshape(C, V)
        den = counts.sum(1) + self.alpha * V
        self.logp = np.log(counts + self.alpha) - np.log(den)[:, None]
        self.unk = np.log(self.alpha) - np.log(den)     # 训练时没见过的 n-gram
        y = np.array([lab[c] for c in labels])
        self.prior = np.log(np.bincount(y, minlength=C) / len(labels))
        return self

    def scores(self, text):
        """每一类的对数概率（差一个常数），顺序和 self.labels 一样。"""
        idx = [self.index.get(g, -1) for g in grams(text, self.ngram)]
        known = [j for j in idx if j >= 0]
        n_unk = len(idx) - len(known)
        return self.prior + n_unk * self.unk + self.logp[:, known].sum(1)

    def predict(self, text):
        return self.labels[int(np.argmax(self.scores(text)))]

    def fingerprint(self):
        """模型的指纹：参数一样，指纹就一样；差一个数，指纹就不同。"""
        h = hashlib.sha256()
        head = [list(self.ngram), self.alpha, self.labels, self.vocab]
        h.update(json.dumps(head, ensure_ascii=False).encode("utf-8"))
        for a in (self.prior, self.unk, self.logp):
            h.update(np.ascontiguousarray(a, dtype="<f8").tobytes())
        return h.hexdigest()
