"""这门课的公共部分：数据、分类器、按章分组的交叉验证。
数据和分类器都来自上一门课（03 数据工程）：
  paragraphs-clean.jsonl  2593 段课程笔记，每段标着它属于哪门课（12 类）
  textclf.py              字的 n-gram + 多项式朴素贝叶斯
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DE = os.path.normpath(os.path.join(HERE, "..", "..", "03-数据工程", "代码示例"))
sys.path.insert(0, DE)
import textclf  # noqa: E402


def load():
    path = os.path.join(DE, "data", "paragraphs-clean.jsonl")
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    courses = sorted({r["course"] for r in rows})
    y = np.array([courses.index(r["course"]) for r in rows])
    return rows, courses, y


def chapter_groups(rows):
    """每段所在的章；近似重复的一组段落跟着组里第一段的章走。"""
    first = {}
    for r in rows:
        first.setdefault(r["dup_group"], f"{r['course']}#{r['chapter']}")
    return [first[r["dup_group"]] for r in rows]


def group_folds(groups, k, seed):
    """同一章的段落只进同一折；每门课的几章轮流分到不同的折，
    这样无论哪一折做测试，每门课在训练集里都还有章节。"""
    rng = np.random.default_rng(seed)
    by_course = {}
    for g in sorted(set(groups)):
        by_course.setdefault(g.split("#")[0], []).append(g)
    fold_of, start = {}, 0
    for course in sorted(by_course):
        chs = by_course[course]
        for i, j in enumerate(rng.permutation(len(chs))):
            fold_of[chs[j]] = (start + i) % k
        start += len(chs)
    f = np.array([fold_of[g] for g in groups])
    return [np.flatnonzero(f == i) for i in range(k)]


def scores(model, X, rows):
    """每段对每一类的对数得分 log p(类) + Σ log p(字|类)，形状 (段数, 类数)。"""
    indptr, indices, data, _ = X
    out = np.empty((len(rows), len(model.prior)))
    for k, i in enumerate(rows):
        a, b = indptr[i], indptr[i + 1]
        out[k] = model.prior + model.logp[:, indices[a:b]] @ data[a:b]
    return out


def nested(X, y, C, folds, alpha=0.1, prior=True):
    """5 折，每折轮流当测试：第 k 折测试，第 k+1 折验证，其余三折训练。
    返回 test (n, C)：每段作为测试时得到的分数；
         val  (n, C)：每段作为验证时得到的分数（来自上一折的模型）。
    验证集用来定温度、定阈值，测试集只用来报告成绩。"""
    n, K = len(y), len(folds)
    test, val = np.empty((n, C)), np.empty((n, C))
    for k in range(K):
        te, va = folds[k], folds[(k + 1) % K]
        tr = np.setdiff1d(np.arange(n), np.concatenate([te, va]))
        m = textclf.NaiveBayes(alpha).fit(X, tr, y, C)
        if not prior:
            m.prior = np.full(C, -np.log(C))
        test[te] = scores(m, X, te)
        val[va] = scores(m, X, va)
    return test, val


def fold_id(folds, n):
    f = np.empty(n, dtype=np.int64)
    for k, idx in enumerate(folds):
        f[idx] = k
    return f
