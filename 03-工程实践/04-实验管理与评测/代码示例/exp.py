"""一次实验：按配置训练、按章分组交叉验证，返回结果和每段的预测。
配置的各项见 config.py。训练数据的筛选（min_len、drop_kinds）只作用于训练折，
评测永远在全部段落上做，否则不同配置的成绩没法比较。
"""
import re

import numpy as np

import common as cm
import metrics as mt

WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]+")


def featurize(texts, ngram, words):
    """字的 n-gram；words 为真时，再把英文单词整个当作一个特征。"""
    vocab, indptr, indices, data = {}, [0], [], []
    for t in texts:
        toks = cm.textclf.ngrams(t, tuple(ngram))
        if words:
            toks += ["W:" + w.lower() for w in WORD.findall(t)]
        counts = {}
        for g in toks:
            j = vocab.setdefault(g, len(vocab))
            counts[j] = counts.get(j, 0) + 1
        indices.extend(counts)
        data.extend(counts.values())
        indptr.append(len(indices))
    return np.array(indptr), np.array(indices), np.array(data, float), len(vocab)


def run(cfg, rows, courses, y, log=None):
    n, C = len(y), len(courses)
    X = featurize([r["text"] for r in rows], cfg["features"]["ngram"],
                  cfg["features"]["words"])
    folds = cm.group_folds(cm.chapter_groups(rows), cfg["eval"]["folds"],
                           cfg["eval"]["seed"])
    usable = np.array([len(r["text"]) >= cfg["data"]["min_len"] and
                       r["kind"] not in cfg["data"]["drop_kinds"] for r in rows])
    pred = np.empty(n, dtype=np.int64)
    for k, te in enumerate(folds):
        tr = np.setdiff1d(np.flatnonzero(usable), te)
        m = cm.textclf.NaiveBayes(cfg["model"]["alpha"]).fit(X, tr, y, C)
        if not cfg["model"]["prior"]:
            m.prior = np.full(C, -np.log(C))
        pred[te] = m.predict(X, te)
        if log:
            log(k, acc=round(float((pred[te] == y[te]).mean()), 4), n=len(te))
    M = mt.confusion_matrix(y, pred, C)
    _, _, F, _ = mt.per_class(M)
    return {"acc": round(float(np.trace(M) / n), 4),
            "macro_f1": round(float(F.mean()), 4),
            "f1": {courses[i]: round(float(F[i]), 4) for i in range(C)}}, pred
