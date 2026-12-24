"""字的 n-gram + 多项式朴素贝叶斯，纯 Python 写的参照版本（就是 v2 的 model.py）。
慢，但每一步都看得清楚；tests/ 拿它来检查 model.py 算得对不对。"""
import math
from collections import Counter, defaultdict


def grams(text, ns):
    t = " ".join(text.split())
    return [t[i:i + n] for n in ns for i in range(len(t) - n + 1)]


class NaiveBayes:
    def __init__(self, ngram=(1, 2), alpha=0.1):
        self.ngram, self.alpha = tuple(ngram), alpha

    def fit(self, texts, labels):
        self.count, self.docs = defaultdict(Counter), Counter(labels)
        for t, y in zip(texts, labels):
            self.count[y].update(grams(t, self.ngram))
        self.vocab = len({g for c in self.count.values() for g in c})
        self.total = {c: sum(cnt.values()) for c, cnt in self.count.items()}
        self.n = len(labels)
        return self

    def scores(self, text):
        gs, a = grams(text, self.ngram), self.alpha
        out = {}
        for c in sorted(self.count):
            s = math.log(self.docs[c] / self.n)
            den = self.total[c] + a * self.vocab
            for g in gs:
                s += math.log((self.count[c][g] + a) / den)
            out[c] = s
        return out

    def predict(self, text):
        sc = self.scores(text)
        return max(sc, key=sc.get)
