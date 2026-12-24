"""第 2 章第 3 节：金丝雀要看多久。
老版本的错误率 0.5%，新版本如果把它翻倍到 1.0%，要看多少个请求才能发现？
1) 固定样本量的检验：需要多少请求，按流量和金丝雀的比例折算成时间
2) 每分钟看一次结果、一显著就下结论（“偷看”）：误报率远超 5%
3) 序贯概率比检验（SPRT）：边看边判，误报率仍然受控
只用标准库和 NumPy，模拟用固定的种子。"""
import json
import math
import sys
from statistics import NormalDist

import numpy as np

Z = NormalDist().inv_cdf


def sample_size(p0, p1, alpha=0.05, power=0.8):
    """两组比例比较（双侧检验）每组需要的样本量。"""
    pbar = (p0 + p1) / 2
    a = Z(1 - alpha / 2) * math.sqrt(2 * pbar * (1 - pbar))
    b = Z(power) * math.sqrt(p0 * (1 - p0) + p1 * (1 - p1))
    return math.ceil((a + b) ** 2 / (p1 - p0) ** 2)


def sample_size_known(p0, p1, alpha=0.05, power=0.8):
    """老版本的错误率 p0 当作已知，只检验新版本是否更差（单侧）的样本量。"""
    a = Z(1 - alpha) * math.sqrt(p0 * (1 - p0))
    b = Z(power) * math.sqrt(p1 * (1 - p1))
    return math.ceil((a + b) ** 2 / (p1 - p0) ** 2)


def ztest(x0, n0, x1, n1):
    """两组错误率之差的 z 统计量（合并方差）。"""
    p = (x0 + x1) / (n0 + n1)
    se = math.sqrt(max(p * (1 - p) * (1 / n0 + 1 / n1), 1e-300))
    return (x1 / n1 - x0 / n0) / se


def sprt(errors, p0, p1, alpha=0.05, beta=0.2):
    """Wald 的序贯检验：逐个请求累加对数似然比，越过上界判“新版本更差”，
    越过下界判“没问题”。返回 (结论, 用了多少个请求)。"""
    up, low = math.log((1 - beta) / alpha), math.log(beta / (1 - alpha))
    w1, w0 = math.log(p1 / p0), math.log((1 - p1) / (1 - p0))
    llr = np.cumsum(np.where(errors, w1, w0))
    hit = np.flatnonzero((llr >= up) | (llr <= low))
    if not len(hit):
        return "未定", len(errors)
    i = hit[0]
    return ("更差" if llr[i] >= up else "没问题"), int(i + 1)


def main():
    out = {}
    p0, p1 = 0.005, 0.010
    n = sample_size(p0, p1)
    print(f"1) 错误率 {p0:.1%} → {p1:.1%}：两组各需要 {n:,} 个请求"
          "（双侧 5% 显著性，80% 的把握发现）")
    print("   金丝雀拿到这么多请求要多久（分钟）：")
    print("   总流量（每秒）   金丝雀 1%    5%     25%")
    rows = []
    for rate in [10, 100, 1000]:
        mins = [n / (rate * s) / 60 for s in (0.01, 0.05, 0.25)]
        rows.append([rate] + mins)
        print(f"   {rate:>8}        " + "".join(f"{m:9.1f}" for m in mins))
    small = sample_size(0.005, 0.006)
    print(f"   如果只是从 0.5% 变成 0.6%：每组要 {small:,} 个，是上面的 "
          f"{small / n:.0f} 倍")
    out["n"], out["rows"], out["small"] = n, rows, small

    print("\n2) 新旧版本其实一样（都是 0.5%），每秒 100 个请求、金丝雀 5%，"
          "看 60 分钟")
    rng = np.random.default_rng(0)
    trials, per_min = 2000, 100 * 60
    hits_peek, hits_end, first = 0, 0, []
    z = Z(0.975)
    for _ in range(trials):
        e1 = rng.binomial(int(per_min * 0.05), p0, 60).cumsum()
        e0 = rng.binomial(int(per_min * 0.95), p0, 60).cumsum()
        n1 = per_min * 0.05 * np.arange(1, 61)
        n0 = per_min * 0.95 * np.arange(1, 61)
        zs = [abs(ztest(a, b, c, d)) for a, b, c, d in zip(e0, n0, e1, n1)]
        sig = [k for k, v in enumerate(zs) if v > z]
        if sig:
            hits_peek += 1
            first.append(sig[0] + 1)
        hits_end += zs[-1] > z
    print(f"   只在第 60 分钟检验一次：误报 {hits_end / trials:.1%}")
    print(f"   每分钟检验一次，一显著就回滚：误报 {hits_peek / trials:.1%}"
          f"（误报的那些，一半在前 {int(np.median(first))} 分钟内）")
    out["peek"] = [hits_end / trials, hits_peek / trials]

    print("\n3) 序贯检验（SPRT），每个金丝雀请求看完就更新一次")
    res = {}
    for name, p in [("新版本没问题（0.5%）", p0), ("新版本有问题（1.0%）", p1)]:
        rng = np.random.default_rng(1)
        verdicts, used = [], []
        for _ in range(trials):
            v, k = sprt(rng.random(20 * n) < p, p0, p1)
            verdicts.append(v)
            used.append(k)
        worse = verdicts.count("更差") / trials
        med = int(np.median(used))
        res[name] = [worse, med, float(np.mean(used))]
        print(f"   {name}：判为“更差”的比例 {worse:.1%}，"
              f"用的请求数中位数 {med:,}，平均 {np.mean(used):,.0f}")
    nk = sample_size_known(p0, p1)
    print(f"   同样把 0.5% 当作已知、只检验“是否更差”，固定样本量要 {nk:,} 个；")
    print("   SPRT 平均用的请求少三四成，判错的比例仍在设定的 5% 和 20% 左右")
    out["known"] = nk
    out["sprt"] = res
    if len(sys.argv) > 1:
        json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False)


if __name__ == "__main__":
    main()
