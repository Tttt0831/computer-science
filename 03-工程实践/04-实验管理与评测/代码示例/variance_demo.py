"""同一个实验跑两次结果不一样：随机性有多大、置信区间、配对比较。
A：一层 256 个隐藏单元的全连接网络，训练 5 轮；B：A 加上 dropout 0.2。
运行：python variance_demo.py [结果.json]      （约 8 分钟）
"""
import json
import sys
import time

import numpy as np

import fmnist as fm
import stats as st

A = {"epochs": 5}
B = {"epochs": 5, "dropout": 0.2}
K = 20


def main():
    t0 = time.time()
    data = fm.load()
    out = {}
    acc = lambda r: float(r["test"].mean())

    print(f"1) 同一份配置 A，只改随机种子（测试集 10000 张，每种 {K} 次）")
    r1, r2 = fm.train(data, A, 0, 0), fm.train(data, A, 0, 0)
    same = int((r1["pred"] == r2["pred"]).sum())
    print(f"   同一对种子跑两次：{same} 个预测相同，准确率都是 {acc(r1):.2%}")
    runs = {}
    for name, f in [("init", lambda s: (s, 0)), ("data", lambda s: (0, s)),
                    ("both", lambda s: (s, s))]:
        runs[name] = [fm.train(data, A, *f(s)) for s in range(K)]
    runs["cos"] = [fm.train(data, A, s, s, cosine=True) for s in range(K)]
    runs["B"] = [fm.train(data, B, s, s) for s in range(K)]
    labels = {"init": "只改初始权重", "data": "只改数据顺序", "both": "两个都改",
              "cos": "两个都改，学习率余弦衰减到 0"}
    out["seeds"] = {}
    for name in ["init", "data", "both", "cos"]:
        a = np.array([acc(r) for r in runs[name]])
        out["seeds"][name] = a.tolist()
        pad = 30 - sum(ord(c) > 127 for c in labels[name])
        print(f"   {labels[name]:<{pad}}平均 {a.mean():.2%}  "
              f"标准差 {a.std(ddof=1):.2%}  范围 {a.min():.2%} – {a.max():.2%}")
    P = np.array([r["pred"] for r in runs["both"]])
    dis = [(P[i] != P[j]).mean() for i in range(K) for j in range(i + 1, K)]
    a = np.array(out["seeds"]["both"])
    gap = [abs(a[i] - a[j]) for i in range(K) for j in range(i + 1, K)]
    print(f"   任意两次运行：准确率平均差 {np.mean(gap):.2%}，"
          f"却有 {np.mean(dis):.1%} 的图片判得不一样")
    out["disagree"] = float(np.mean(dis))

    print("\n2) 一次运行的成绩有多准（A，种子 0）")
    c0 = runs["both"][0]["test"]
    p, lo, hi, se = st.binom_ci(c0)
    print(f"   准确率 {p:.2%}，标准误 √(p(1−p)/n) = {se:.2%}，"
          f"95% 区间 [{lo:.2%}, {hi:.2%}]")
    bs = st.bootstrap(lambda i: c0[i].mean(), len(c0))
    blo, bhi = st.percentile_ci(bs)
    print(f"   自助法（测试集有放回地重抽 2000 次）："
          f"95% 区间 [{blo:.2%}, {bhi:.2%}]")
    out["ci"] = {"p": p, "lo": lo, "hi": hi, "blo": blo, "bhi": bhi, "sizes": []}
    for n in [200, 1000, 10000]:
        half = 1.96 * np.sqrt(p * (1 - p) / n)
        out["ci"]["sizes"].append([n, half])
        print(f"   测试集 {n:>5} 张：区间半宽 ±{half:.2%}")
    for k in [3, 5, K]:
        m, lo, hi = st.mean_ci(a[:k])
        print(f"   {k:>2} 个种子的平均：{m:.2%}，95% 区间 [{lo:.2%}, {hi:.2%}]"
              f"（t 分位数 {st.t_quantile(0.975, k - 1):.3f}）")
        out["ci"].setdefault("seeds", []).append([k, m, lo, hi])

    print("\n3) A 和 B（A 加 dropout 0.2）比一比")
    ca, cb = runs["both"][0]["test"], runs["B"][0]["test"]
    pa, pb, n = ca.mean(), cb.mean(), len(ca)
    d = pb - pa
    half = 1.96 * np.sqrt(pa * (1 - pa) / n + pb * (1 - pb) / n)
    print(f"   种子 0：A {pa:.2%}，B {pb:.2%}，差 {d:+.2%}")
    print(f"   当成两个独立的成绩：差的 95% 区间 "
          f"[{d - half:+.2%}, {d + half:+.2%}]")
    n11, n10 = int((ca & cb).sum()), int((ca & ~cb).sum())
    n01, n00 = int((~ca & cb).sum()), int((~ca & ~cb).sum())
    print(f"   逐张对照：都对 {n11}，只有 A 对 {n10}，只有 B 对 {n01}，都错 {n00}")
    bd = st.bootstrap(lambda i: cb[i].mean() - ca[i].mean(), n)
    dlo, dhi = st.percentile_ci(bd)
    pv = st.mcnemar_exact(n10, n01)
    print(f"   配对自助法：差的 95% 区间 [{dlo:+.2%}, {dhi:+.2%}]；"
          f"McNemar 检验 p = {pv:.3f}")
    ua = st.bootstrap(lambda i: ca[i].mean(), n, seed=1)
    ub = st.bootstrap(lambda i: cb[i].mean(), n, seed=2)
    hist = lambda v: np.histogram(v, 60, (-0.02, 0.02))[0].tolist()
    out["pair"] = {"pa": pa, "pb": pb, "half": half, "tab": [n11, n10, n01, n00],
                   "dlo": dlo, "dhi": dhi, "p": pv,
                   "hist_unpaired": hist(ub - ua), "hist_paired": hist(bd)}
    b = np.array([acc(r) for r in runs["B"]])
    diff = b - a
    m, lo, hi = st.mean_ci(diff)
    print(f"   {K} 对种子（A 和 B 用同一对种子）：B 赢了 {(diff > 0).sum()} 次，"
          f"平均差 {m:+.2%}")
    print(f"   平均差的 95% 区间 [{lo:+.2%}, {hi:+.2%}]")
    cross = (b[None, :] > a[:, None]).mean()
    print(f"   各跑一次、种子随便取：B 看上去更好的概率 {cross:.0%}")
    print(f"   A 自己的 5 个种子：最好比最差高 {a[:5].max() - a[:5].min():.2%}")
    out["pair"].update({"A": a.tolist(), "B": b.tolist(), "m": m, "lo": lo,
                        "hi": hi, "cross": float(cross)})
    print(f"\n   用时 {time.time() - t0:.0f} 秒")
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, default=float)


if __name__ == "__main__":
    main()
