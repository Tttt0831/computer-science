"""从零写一个很小的文本分类器：字的 n-gram + 多项式朴素贝叶斯。
这一章用它来比较各种划分方法，所以它只需要快、确定、足够简单。
"""
import numpy as np


def ngrams(text, ns=(1, 2)):
    t = " ".join(text.split())
    return [t[i:i + n] for n in ns for i in range(len(t) - n + 1)]


def featurize(texts, ns=(1, 2)):
    """把每段文字变成稀疏的计数向量，按行压缩存储（CSR）：
    第 i 段的特征编号是 indices[indptr[i]:indptr[i+1]]，次数在 data 的同一位置。"""
    vocab, indptr, indices, data = {}, [0], [], []
    for t in texts:
        counts = {}
        for g in ngrams(t, ns):
            j = vocab.setdefault(g, len(vocab))
            counts[j] = counts.get(j, 0) + 1
        indices.extend(counts)
        data.extend(counts.values())
        indptr.append(len(indices))
    return (np.array(indptr), np.array(indices), np.array(data, dtype=np.float64),
            len(vocab))


class NaiveBayes:
    def __init__(self, alpha=0.1):
        self.alpha = alpha

    def fit(self, X, rows, y, n_classes, keep=None):
        """只用 rows 这些行训练；keep 是可选的特征掩码（特征选择用）。"""
        indptr, indices, data, V = X
        # 每个非零元属于哪一段
        doc = np.repeat(np.arange(len(indptr) - 1), np.diff(indptr))
        m = np.isin(doc, rows)
        counts = np.zeros((n_classes, V))
        np.add.at(counts, (y[doc[m]], indices[m]), data[m])
        seen = counts.sum(0) > 0                    # 训练集里没出现过的特征不算
        if keep is not None:
            seen &= keep
        tot = counts[:, seen].sum(1, keepdims=True) + self.alpha * seen.sum()
        self.logp = np.where(seen, np.log((counts + self.alpha) / tot), 0.0)
        prior = np.bincount(y[rows], minlength=n_classes) + 1
        self.prior = np.log(prior / prior.sum())
        return self

    def predict(self, X, rows):
        indptr, indices, data, _ = X
        out = np.empty(len(rows), dtype=np.int64)
        for k, i in enumerate(rows):
            a, b = indptr[i], indptr[i + 1]
            out[k] = np.argmax(self.prior + self.logp[:, indices[a:b]] @ data[a:b])
        return out


def accuracy(X, y, train, test, n_classes, alpha=0.1, keep=None):
    model = NaiveBayes(alpha).fit(X, train, y, n_classes, keep)
    return float((model.predict(X, test) == y[test]).mean())
