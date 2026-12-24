"""划分与泄漏：同一个分类器、同一份数据，换一种划分方法，成绩能差多少。
任务：由段落文字预测它属于哪门课（12 类）。
数据是上一章清洗后的 paragraphs-clean.jsonl。
运行：python split_demo.py [结果.json]
"""
import json
import os
import sys
import time

import numpy as np

import textclf

HERE = os.path.dirname(os.path.abspath(__file__))


def load():
    path = os.path.join(HERE, "data", "paragraphs-clean.jsonl")
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    courses = sorted({r["course"] for r in rows})
    y = np.array([courses.index(r["course"]) for r in rows])
    return rows, courses, y


def random_folds(n, k, rng):
    return np.array_split(rng.permutation(n), k)


def group_folds(groups, k, rng):
    """同一组（同一章）的段落只进同一折。"""
    uniq = sorted(set(groups))
    order = rng.permutation(len(uniq))
    fold_of = {uniq[g]: i % k for i, g in enumerate(order)}
    f = np.array([fold_of[g] for g in groups])
    return [np.flatnonzero(f == i) for i in range(k)]


def cv(X, y, folds, C, **kw):
    n = len(y)
    accs = [textclf.accuracy(X, y, np.setdiff1d(np.arange(n), te), te, C, **kw)
            for te in folds]
    return float(np.mean(accs)), accs


def chi2_scores(X, y, rows, C):
    """每个特征和类别的相关程度（按“出现与否”算卡方），只用 rows 这些行。"""
    indptr, indices, _, V = X
    doc = np.repeat(np.arange(len(indptr) - 1), np.diff(indptr))
    m = np.isin(doc, rows)
    df = np.zeros((C, V))
    np.add.at(df, (y[doc[m]], indices[m]), 1)
    nc = np.bincount(y[rows], minlength=C)[:, None]
    exp = df.sum(0, keepdims=True) * nc / len(rows)
    return np.where(exp > 0, (df - exp) ** 2 / np.maximum(exp, 1e-12), 0).sum(0)


def main():
    t0 = time.time()
    rows, courses, y = load()
    n, C = len(rows), len(courses)
    X = textclf.featurize([r["text"] for r in rows])
    chapters = [f"{r['course']}#{r['chapter']}" for r in rows]
    out = {}
    print(f"1) {n} 段，{C} 门课，{len(set(chapters))} 章；特征：单字和相邻两字，"
          f"{X[3]} 种")
    print(f"   全猜最多的那门课：{np.bincount(y).max() / n:.1%}")

    print("\n2) 测试集多大才够：随机划分 200 次，每次重新训练、测一次")
    rng = np.random.default_rng(0)
    out["size"] = {}
    for size in [50, 200, 800]:
        accs = []
        for _ in range(200):
            p = rng.permutation(n)
            accs.append(textclf.accuracy(X, y, p[size:], p[:size], C))
        a = np.array(accs)
        out["size"][size] = accs
        print(f"   测试集 {size:>3} 段：平均 {a.mean():.1%}，标准差 {a.std():.1%}，"
              f"最低 {a.min():.1%}，最高 {a.max():.1%}")

    print("\n3) 用测试集挑超参数：24 组超参数，在 B 上挑最好的，"
          "再到没用过的 C 上测")
    grid = [(a, ns) for a in [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
            for ns in [(1,), (1, 2), (2,), (1, 2, 3)]]
    feats = {ns: textclf.featurize([r["text"] for r in rows], ns)
             for ns in {g[1] for g in grid}}
    out["tune"] = {}
    for bsize in [n // 5, 100]:
        gaps = []
        for rep in range(50):
            p = np.random.default_rng(100 + rep).permutation(n)
            k = n * 6 // 10
            tr, b, c = p[:k], p[k:k + bsize], p[n * 8 // 10:]
            on_b = [textclf.accuracy(feats[ns], y, tr, b, C, alpha=a)
                    for a, ns in grid]
            a, ns = grid[int(np.argmax(on_b))]
            on_c = textclf.accuracy(feats[ns], y, tr, c, C, alpha=a)
            gaps.append(max(on_b) - on_c)
        g = np.array(gaps)
        out["tune"][bsize] = gaps
        print(f"   B 有 {bsize:>3} 段：挑出来的那组，"
              f"B 上的成绩平均比 C 上高 {g.mean():.1%}，"
              f"50 次里 {(g > 0).mean():.0%} 是 B 更高")

    print("\n4) 泄漏一：id 里藏着答案")
    ids = np.array([r["id"] for r in rows], dtype=np.float64)
    p = np.random.default_rng(1).permutation(n)
    tr, te = np.sort(p[n // 5:]), p[:n // 5]

    def nn_id(train, test, id_of):
        pos = np.searchsorted(id_of[train], id_of[test]).clip(1, len(train) - 1)
        left, right = train[pos - 1], train[pos]
        pick = np.where(np.abs(id_of[test] - id_of[left]) <= np.abs(id_of[right] -
                        id_of[test]), left, right)
        return float((y[pick] == y[test]).mean())
    print(f"   只看 id、找最近的训练样本：随机划分 {nn_id(tr, te, ids):.1%}")
    last = {}
    for i, r in enumerate(rows):
        last[r["course"]] = max(last.get(r["course"], 0), r["chapter"])
    new = np.array([r["chapter"] == last[r["course"]] for r in rows])
    old_i, new_i = np.flatnonzero(~new), np.flatnonzero(new)
    ids2 = ids.copy()
    ids2[new_i] = ids.max() + 1 + np.arange(len(new_i))   # 后补的章节排在文件末尾
    print(f"   每门课最后一章当作“后来补写的”（{len(new_i)} 段，id 接在最后）："
          f"{nn_id(old_i, new_i, ids2):.1%}")
    txt_new = textclf.accuracy(X, y, old_i, new_i, C)
    print(f"   同样的划分，用文字分类：{txt_new:.1%}")
    out["leak_id"] = [nn_id(tr, te, ids), nn_id(old_i, new_i, ids2), txt_new]

    print("\n5) 泄漏二：先用全部数据挑特征，再划分"
          "（标签是随机打乱的，本该学不到东西）")
    yr = np.random.default_rng(2).permutation(y)
    folds = random_folds(n, 5, np.random.default_rng(3))
    chance = np.bincount(yr).max() / n
    res = {}
    for K in [200, 1000, 5000]:
        s = chi2_scores(X, yr, np.arange(n), C)
        keep = np.zeros(X[3], bool)
        keep[np.argsort(-s)[:K]] = True
        leaky, _ = cv(X, yr, folds, C, keep=keep)
        accs = []
        for te in folds:
            trn = np.setdiff1d(np.arange(n), te)
            s = chi2_scores(X, yr, trn, C)
            kp = np.zeros(X[3], bool)
            kp[np.argsort(-s)[:K]] = True
            accs.append(textclf.accuracy(X, yr, trn, te, C, keep=kp))
        res[K] = [leaky, float(np.mean(accs))]
        print(f"   留 {K:>4} 个特征：先挑后分 {leaky:5.1%}，"
              f"每折只用训练部分挑 {np.mean(accs):5.1%}")
    print(f"   （全猜最多的那一类：{chance:.1%}）")
    out["leak_fs"] = {"chance": chance, "res": res}

    print("\n6) 随机划分和按章划分（5 折交叉验证）")
    rf = random_folds(n, 5, np.random.default_rng(4))
    gf = group_folds(chapters, 5, np.random.default_rng(4))
    r_mean, r_accs = cv(X, y, rf, C)
    g_mean, g_accs = cv(X, y, gf, C)
    for name, m, accs in [("随机", r_mean, r_accs), ("按章", g_mean, g_accs)]:
        folds_txt = "、".join(f"{a:.1%}" for a in accs)
        print(f"   {name}划分：{m:.1%}（各折 {folds_txt}）")
    print(f"   每门课最后一章做测试：{txt_new:.1%}")
    out["split"] = {"random": r_accs, "group": g_accs, "last": txt_new}
    # 给网页画图用：每章在两种划分下各折有几段；每段的 id、课程、是否“后补的”
    keys = sorted(set(chapters), key=lambda k: (courses.index(k.split("#")[0]),
                                                int(k.split("#")[1])))
    fold_count = {k: [[0] * 5, [0] * 5] for k in keys}
    for which, folds in enumerate([rf, gf]):
        for f, te in enumerate(folds):
            for i in te:
                fold_count[chapters[i]][which][f] += 1
    out["chapters"] = [[courses.index(k.split("#")[0]), int(k.split("#")[1])]
                       + fold_count[k] for k in keys]
    out["courses"] = courses
    out["rows"] = [[int(rows[i]["id"]), int(y[i]), int(new[i])] for i in range(n)]
    print(f"\n   用时 {time.time() - t0:.0f} 秒")
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False)


if __name__ == "__main__":
    main()
