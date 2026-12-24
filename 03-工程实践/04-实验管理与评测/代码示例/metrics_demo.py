"""指标：同一批预测，换一种量法，结论能差多少。
任务：由段落文字预测它属于哪门课（12 类）；二分类的例子是
“从全部笔记里找出讲操作系统的段落”。
评测方式：按章分组 5 折，每折轮流做测试，下一折做验证，其余三折训练。
运行：python metrics_demo.py [结果.json]
"""
import json
import sys

import numpy as np

import common as cm
import metrics as mt

POS = "操作系统"


def logodds(S, c):
    """“是 c 类”对“是其余任何一类”的对数几率。"""
    rest = np.delete(S, c, 1)
    m = rest.max(1)
    return S[:, c] - (m + np.log(np.exp(rest - m[:, None]).sum(1)))


def cost_of(y, pred, c_fn):
    tp, fp, fn, tn = mt.confusion(y, pred)
    return fp + c_fn * fn


def main():
    rows, courses, y = cm.load()
    n, C = len(y), len(courses)
    X = cm.textclf.featurize([r["text"] for r in rows])
    folds = cm.group_folds(cm.chapter_groups(rows), 5, seed=0)
    fid = cm.fold_id(folds, n)
    S, V = cm.nested(X, y, C, folds)
    pred = S.argmax(1)
    c = courses.index(POS)
    yb = y == c
    s = logodds(S, c)
    out = {"courses": courses}

    print(f"1) {n} 段，{C} 门课；正类“{POS}”{yb.sum()} 段，"
          f"占 {yb.mean():.1%}")
    M = mt.confusion_matrix(y, pred, C)
    P, R, F, sup = mt.per_class(M)
    print(f"   12 类准确率 {np.mean(pred == y):.1%}；各门课的召回率从 "
          f"{R.min():.0%} 到 {R.max():.0%}")
    rules = [("全猜“不是”", np.zeros(n, bool)), ("模型，分数 ≥ 0", s >= 0),
             ("全猜“是”", np.ones(n, bool))]
    out["rules"] = []
    for name, pr in rules:
        tp, fp, fn, tn = mt.confusion(yb, pr)
        p, r, f1 = mt.prf(tp, fp, fn)
        out["rules"].append([name, tp, fp, fn, tn])
        print(f"   {name:<10}准确率 {(tp + tn) / n:6.1%}   召回率 {r:6.1%}   "
              f"精确率 {p:6.1%}")

    print("\n2) 分数 ≥ 0 时的混淆矩阵")
    tp, fp, fn, tn = mt.confusion(yb, s >= 0)
    p, r, f1 = mt.prf(tp, fp, fn)
    print(f"   TP {tp}  FP {fp}  FN {fn}  TN {tn}")
    print(f"   精确率 {tp}/{tp + fp} = {p:.1%}   召回率 {tp}/{tp + fn} = {r:.1%}"
          f"   F1 {f1:.1%}")
    pa, ra, fa = mt.prf(int(yb.sum()), int((~yb).sum()), 0)
    print(f"   全猜“是”：精确率 {pa:.1%}，召回率 {ra:.0%}，"
          f"算术平均 {(pa + ra) / 2:.1%}，F1 只有 {fa:.1%}")

    print("\n3) 扫过所有阈值")
    for t in [-100, -50, 0, 50, 100]:
        tp, fp, fn, tn = mt.confusion(yb, s >= t)
        p, r, _ = mt.prf(tp, fp, fn)
        print(f"   阈值 {t:>4}：判为正 {tp + fp:>4} 段，精确率 {p:5.1%}，"
              f"召回率 {r:5.1%}，FPR {fp / (fp + tn):5.1%}")
    fpr, tpr = mt.roc(yb, s)
    roc_auc, ap = mt.auc(fpr, tpr), mt.average_precision(yb, s)
    pos, neg = s[yb], s[~yb]
    pairs = (pos[:, None] > neg[None, :]).mean() + \
        0.5 * (pos[:, None] == neg[None, :]).mean()
    print(f"   ROC 曲线下面积 {roc_auc:.3f}；逐对比较 {len(pos)}×{len(neg)} 对，"
          f"正样本分数更高的比例 {pairs:.3f}")
    print(f"   AP（PR 曲线下面积）{ap:.3f}；随机打分的 AP ≈ 正类比例 "
          f"{yb.mean():.3f}")
    print("   改变正类比例（每种比例随机抽 200 次取平均）：")
    rng = np.random.default_rng(1)
    pi, ni = np.flatnonzero(yb), np.flatnonzero(~yb)
    grid = np.linspace(0, 1, 101)
    out["base"] = []
    for rate in [0.5, yb.mean(), 0.01]:
        aucs, aps, rocs, prs = [], [], [], []
        for _ in range(200):
            if rate >= yb.mean():       # 正样本全留，负样本抽一部分
                k = int(round(len(pi) * (1 - rate) / rate))
                idx = np.r_[pi, rng.choice(ni, k, replace=False)]
            else:                       # 负样本全留，正样本抽一部分
                k = int(round(len(ni) * rate / (1 - rate)))
                idx = np.r_[rng.choice(pi, k, replace=False), ni]
            f, t = mt.roc(yb[idx], s[idx])
            rc, pc = mt.pr(yb[idx], s[idx])
            aucs.append(mt.auc(f, t))
            aps.append(mt.average_precision(yb[idx], s[idx]))
            rocs.append(np.interp(grid, f, t))
            # 某个召回率下能做到的最高精确率
            prs.append([pc[rc >= g].max() for g in grid])
        print(f"   正类占 {rate:5.1%}：ROC 面积 {np.mean(aucs):.3f}，"
              f"AP {np.mean(aps):.3f}")
        out["base"].append({"rate": rate, "auc": float(np.mean(aucs)),
                            "ap": float(np.mean(aps)),
                            "roc": np.mean(rocs, 0).round(4).tolist(),
                            "pr": np.mean(prs, 0).round(4).tolist()})

    print("\n4) 12 类的概率可信吗（置信度 = 最大的那个概率）")
    Praw = mt.softmax(S)
    conf, ok = Praw.max(1), pred == y
    print(f"   原始：平均置信度 {conf.mean():.1%}，准确率 {ok.mean():.1%}；"
          f"{np.mean(conf > 0.99):.0%} 的段落置信度超过 99%")
    print(f"         ECE {mt.ece(conf, ok):.3f}，负对数似然 {mt.nll(S, y):.2f}")
    Ts = [mt.fit_temperature(V[folds[(k + 1) % 5]], y[folds[(k + 1) % 5]])
          for k in range(5)]
    print("   在验证折上拟合温度 T：" + "、".join(f"{t:.1f}" for t in Ts))
    Z = S / np.array(Ts)[fid][:, None]
    Pt = mt.softmax(Z)
    conf_t = Pt.max(1)
    print(f"   除以 T 之后：平均置信度 {conf_t.mean():.1%}，准确率 "
          f"{np.mean(Pt.argmax(1) == y):.1%}，ECE {mt.ece(conf_t, ok):.3f}，"
          f"负对数似然 {mt.nll(Z, y):.2f}")
    X1 = cm.textclf.featurize([r["text"] for r in rows], (1,))
    S1, V1 = cm.nested(X1, y, C, folds)
    T1 = [mt.fit_temperature(V1[folds[(k + 1) % 5]], y[folds[(k + 1) % 5]])
          for k in range(5)]
    print(f"   只用单字特征（不再把同一处文字既当单字又当两字算）："
          f"T 降到 {np.mean(T1):.1f}")
    tgrid = np.exp(np.linspace(0, np.log(300), 41))
    out["calib"] = {
        "raw": mt.reliability(conf, ok), "after": mt.reliability(conf_t, ok),
        "Ts": Ts, "T1": T1, "ece": [mt.ece(conf, ok), mt.ece(conf_t, ok)],
        "nll": [mt.nll(S, y), mt.nll(Z, y)],
        "grid": [[float(t), mt.ece(mt.softmax(S, t).max(1), ok),
                  mt.nll(S, y, t), mt.reliability(mt.softmax(S, t).max(1), ok)]
                 for t in tgrid]}

    print("\n5) 12 类怎样平均")
    print("   课程                      精确率  召回率    F1   段数")
    for i in np.argsort(-sup):
        print(f"   {courses[i]:<{24 - sum(ord(ch) > 127 for ch in courses[i])}}"
              f"{P[i]:7.1%} {R[i]:7.1%} {F[i]:6.1%} {sup[i]:6d}")
    av = mt.averages(M)
    for k, name in [("macro", "宏平均"), ("weighted", "加权平均"),
                    ("micro", "微平均")]:
        p, r, f = av[k]
        print(f"   {name:<{10 - len(name)}}精确率 {p:.1%}  "
              f"召回率 {r:.1%}  F1 {f:.1%}")
    big = np.bincount(y).argmax()
    Mb = mt.confusion_matrix(y, np.full(n, big), C)
    ab = mt.averages(Mb)
    print(f"   全猜最大的一类：微平均 {ab['micro'][2]:.1%}，"
          f"宏平均 F1 {ab['macro'][2]:.1%}")
    print("   测试集的类别比例变了（按类别给每段加权，模型不变）：")
    first = [rows[np.flatnonzero(y == i)[0]] for i in range(C)]
    basic = np.array([r["category"] == "计算机科学基础" for r in first])
    out["mix"] = []
    for name, share in [("原始比例", None), ("基础课占 90%", 0.9),
                        ("PyTorch 课占 90%", 0.1)]:
        if share is None:
            w = np.ones(C)
        else:
            tgt = np.where(basic, share / basic.sum(),
                           (1 - share) / (~basic).sum())
            w = tgt / (sup / n)
        Mw = M * w[:, None]
        Pw, Rw, Fw, _ = mt.per_class(Mw)
        acc = np.trace(Mw) / Mw.sum()
        pad = 18 - sum(ord(ch) > 127 for ch in name)
        print(f"   {name:<{pad}}准确率 {acc:.1%}  宏平均召回率 {Rw.mean():.1%}  "
              f"宏平均 F1 {Fw.mean():.1%}")
        out["mix"].append({"name": name, "acc": acc, "mR": Rw.mean(),
                           "mF": Fw.mean(), "share": (w * sup / (w * sup).sum()
                                                      ).round(4).tolist(),
                           "P": Pw.round(4).tolist(), "R": Rw.round(4).tolist(),
                           "F": Fw.round(4).tolist()})
    out["mc"] = {"M": M.tolist(), "P": P.tolist(), "R": R.tolist(),
                 "F": F.tolist(), "n": sup.tolist(),
                 "basic": basic.tolist(), "avg": av}

    print(f"\n6) 漏掉一段“{POS}”比多报一段贵 c 倍：总代价 = 误报 + c × 漏报")
    p_os = Pt[:, c]
    print("      c   公式阈值   测试集总代价："
          "阈值 0.5 / 公式 / 验证集上挑 / 事后看最好")
    out["cost"] = []
    for cfn in [1, 3, 10, 30]:
        th = 1 / (1 + cfn)
        tot = {"half": 0, "th": 0, "val": 0}
        for k in range(5):
            te, va = folds[k], folds[(k + 1) % 5]
            pv = mt.softmax(V[va] / Ts[k])[:, c]
            cand = np.r_[0.0, np.unique(pv)]
            best = cand[np.argmin([cost_of(yb[va], pv >= t, cfn) for t in cand])]
            for key, t in [("half", 0.5), ("th", th), ("val", best)]:
                tot[key] += cost_of(yb[te], p_os[te] >= t, cfn)
        cand = np.r_[0.0, np.unique(p_os)]
        oracle = min(cost_of(yb, p_os >= t, cfn) for t in cand)
        print(f"   {cfn:>4}   {th:8.3f}   {tot['half']:>14} / {tot['th']:>4} / "
              f"{tot['val']:>4} / {oracle:>4}   （全猜“不是” {cfn * yb.sum()}）")
        out["cost"].append([cfn, th, tot["half"], tot["th"], tot["val"],
                            oracle, int(cfn * yb.sum())])
    order = np.argsort(-p_os)
    for k in [20, 100]:
        print(f"   只看排在最前面的 {k} 段：精确率 {yb[order[:k]].mean():.0%}")
    out["bin"] = {"s": s.round(1).tolist(), "p": p_os.round(4).tolist(),
                  "y": yb.astype(int).tolist(), "fold": fid.tolist()}
    out["roc_auc"], out["ap"] = roc_auc, ap
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, default=float)


if __name__ == "__main__":
    main()
