"""误差分析：按切片看错误，人工看一批错误，再看改进落在哪些切片上。
模型和评测方式同 exp.py：默认配置，按章分组 5 折交叉验证。
运行：python slices_demo.py [结果.json]
"""
import json
import os
import re
import sys

import numpy as np

import common as cm
import config
import exp
import stats as st

LATIN = re.compile(r"[A-Za-z]")


def slices(rows, courses, y):
    """每个切片 = (维度, 名字, 布尔掩码)。"""
    kinds = [r["kind"] for r in rows]
    big = [k for k in sorted(set(kinds)) if kinds.count(k) >= 40]
    L = np.array([len(r["text"]) for r in rows])
    lat = np.array([len(LATIN.findall(r["text"])) / len(r["text"]) for r in rows])
    cat = np.array([r["category"] for r in rows])
    out = [("类型", k, np.array([x == k for x in kinds])) for k in big]
    out.append(("类型", "其他", np.array([x not in big for x in kinds])))
    for lo, hi in [(0, 30), (30, 60), (60, 120), (120, 10 ** 9)]:
        name = f"{lo}-{hi - 1} 字" if hi < 10 ** 9 else f"{lo} 字以上"
        out.append(("长度", name, (L >= lo) & (L < hi)))
    for c in ["计算机科学基础", "PyTorch"]:
        out.append(("类别", c, cat == c))
    out.append(("英文字母", "不到 30%", lat <= 0.3))
    out.append(("英文字母", "超过 30%", lat > 0.3))
    return out


def main():
    rows, courses, y = cm.load()
    n = len(y)
    cfg, _ = config.load()
    _, pred = exp.run(cfg, rows, courses, y)
    ok = pred == y
    err = int((~ok).sum())
    out = {"courses": courses}

    print(f"1) 默认配置：准确率 {ok.mean():.2%}，{n} 段里错了 {err} 段")

    print("\n2) 按切片看（区间是 95% Wilson 区间）")
    print("   维度      切片              段数  准确率   95% 区间"
          "         占全部错误")
    out["slices"] = []
    for dim, name, m in slices(rows, courses, y):
        p, lo, hi = st.wilson(int(ok[m].sum()), int(m.sum()))
        share = (~ok & m).sum() / err
        pad = 16 - sum(ord(c) > 127 for c in name)
        dpad = 8 - sum(ord(c) > 127 for c in dim)
        print(f"   {dim:<{dpad}}  {name:<{pad}}{m.sum():>6}  {p:6.1%}   "
              f"[{lo:5.1%}, {hi:5.1%}]   {share:6.1%}")
        out["slices"].append([dim, name, int(m.sum()), p, lo, hi, float(share)])

    print("\n3) 最常见的混淆（真实 → 猜成）")
    pairs = {}
    for t, p in zip(y[~ok], pred[~ok]):
        pairs[(t, p)] = pairs.get((t, p), 0) + 1
    top = sorted(pairs.items(), key=lambda kv: -kv[1])
    for (t, p), c in top[:6]:
        print(f"   {courses[t]} → {courses[p]}：{c} 段（{c / err:.1%}）")
    cat = {i: rows[np.flatnonzero(y == i)[0]]["category"]
           for i in range(len(courses))}
    same = sum(c for (t, p), c in pairs.items() if cat[t] == cat[p])
    print(f"   错误里猜成同一类别（基础课猜成基础课、PyTorch 猜成 PyTorch）的占 "
          f"{same / err:.1%}")
    out["pairs"] = [[int(t), int(p), c] for (t, p), c in top[:10]]

    print("\n4) 随机抽 40 个错误，逐条人工看过（标注在 error_review.json）")
    with open(os.path.join(cm.HERE, "error_review.json"), encoding="utf-8") as f:
        review = json.load(f)
    pick = np.sort(np.random.default_rng(0).choice(np.flatnonzero(~ok), 40,
                                                   replace=False))
    ids = [str(rows[i]["id"]) for i in pick]
    assert ids == list(review["标注"]), "抽样和标注对不上，标注要重做"
    lab = [review["标注"][i][0] for i in ids]
    for c in "ABC":
        k = lab.count(c)
        p, lo, hi = st.wilson(k, 40)
        print(f"   {c} {review['类别'][c][:review['类别'][c].index('：')]:<6}"
              f"{k:>3} 个   {p:5.1%}   [{lo:5.1%}, {hi:5.1%}]")
    c_share = lab.count("C") / 40
    ceil = ok.mean() + c_share * err / n
    print(f"   就算 C 类全部修好，准确率最多到 {ceil:.1%} 左右；"
          f"A、B 两类要改标签或任务定义")
    out["review"] = [[ids[j], lab[j], review["标注"][ids[j]][1],
                      courses[y[pick[j]]], courses[pred[pick[j]]],
                      rows[pick[j]]["text"][:80]] for j in range(40)]

    print("\n5) 换成实验记录里排第一的配置（三字片段，alpha 0.01），看改进落在哪")
    cfg2, _ = config.load(overrides=["features.ngram=[1,2,3]", "model.alpha=0.01"])
    _, pred2 = exp.run(cfg2, rows, courses, y)
    ok2 = pred2 == y
    print(f"   总体：{ok.mean():.2%} → {ok2.mean():.2%}")
    out["fix"] = []
    for dim, name, m in slices(rows, courses, y):
        idx = np.flatnonzero(m)
        a, b = ok[idx], ok2[idx]
        bs = st.bootstrap(lambda i: b[i].mean() - a[i].mean(), len(idx))
        lo, hi = st.percentile_ci(bs)
        d = ok2[m].mean() - ok[m].mean()
        pad = 16 - sum(ord(c) > 127 for c in name)
        print(f"   {name:<{pad}}{ok[m].mean():6.1%} → {ok2[m].mean():6.1%}   "
              f"{d:+5.1%}  [{lo:+5.1%}, {hi:+5.1%}]")
        out["fix"].append([dim, name, float(ok[m].mean()), float(ok2[m].mean()),
                           lo, hi])
    fixed = {c: sum(1 for j in range(40) if lab[j] == c and ok2[pick[j]])
             for c in "ABC"}
    print("   人工看过的 40 个错误里，新配置改对了：" +
          "，".join(f"{c} 类 {fixed[c]}/{lab.count(c)}" for c in "ABC"))
    out["fixed"] = fixed
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, default=float)


if __name__ == "__main__":
    main()
