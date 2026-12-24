"""第 3 章第 2 节：延迟要看分位数。
用上一节的服务真实地处理 20000 个请求，记下每个请求的延迟：
1) 平均值、中位数、p99 各说明什么
2) 分位数不能平均：每 1000 个请求算一次 p99，再把这些 p99 平均，和真实的 p99 比
3) 扇出：一个页面同时调 N 个后端、等最慢的那个回来
   （从实测的 20000 个延迟里随机抽样组合，假设各个后端互不相关）
4) 用直方图估分位数：分桶粗细决定误差
5) 对冲请求：等太久就再发一份，谁先回来用谁
   （每个请求在第二个副本上也真的处理一遍，再和“假设两边互不相关”比较）"""
import json
import math
import random
import shutil
import sys
import tempfile
from pathlib import Path

from obs import Histogram
from service_demo import BOT, BUCKETS, WORDS, Service

N = 20000


def workload(seed=3):
    """普通用户一直在发；bot-7 平时很少出现，
    第 7000 到 8000 个请求之间集中发了一阵。"""
    rng, reqs, seen = random.Random(seed), [], []
    for i in range(N):
        p_bot = 0.15 if 7000 <= i < 8000 else 0.004
        if rng.random() < p_bot:
            reqs.append((json.dumps({"text": rng.choice(BOT)}), "bot-7"))
            continue
        if rng.random() < 0.3 and seen:
            text = rng.choice(seen)
        else:
            text = " ".join(rng.choice(WORDS) for _ in range(rng.randint(3, 12)))
            seen.append(text)
        reqs.append((json.dumps({"text": text}), f"user-{rng.randrange(50)}"))
    return reqs


def pad(s, w):
    """按显示宽度补空格：汉字占两格。"""
    return s + " " * (w - sum(2 if ord(c) > 0x2E80 else 1 for c in s))


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def main():
    out = {}
    tmp = Path(tempfile.mkdtemp())             # 两个副本的数据库，最后删掉
    svc, svc_b = Service(tmp / "a.db"), Service(tmp / "b.db")
    lat, lat_b = [], []
    for b, c in workload():                 # 第二个副本收到同样的请求，留给 5) 用
        lat.append(svc.handle(b, c)[1])
        lat_b.append(svc_b.handle(b, c)[1])

    print(f"1) {N} 个请求的延迟（毫秒）")
    mean = sum(lat) / N
    qs = {q: pct(lat, q) for q in [0.5, 0.9, 0.99, 0.999]}
    print(f"   平均 {mean:.2f}   " +
          "   ".join(f"p{q * 100:g} {v:.2f}" for q, v in qs.items()) +
          f"   最大 {max(lat):.1f}")
    print(f"   {sum(x < mean for x in lat) / N:.0%} 的请求比平均值快；"
          f"最慢的 1% 占了总时间的 "
          f"{sum(sorted(lat)[-N // 100:]) / sum(lat):.0%}")
    edges = [10 ** (k / 10) for k in range(-5, 24)]   # 0.3 到 200 ms，对数分桶
    hist = [sum(a <= x < b for x in lat) for a, b in zip(edges, edges[1:])]
    out["dist"] = {"mean": mean, "q": {str(q): v for q, v in qs.items()},
                   "max": max(lat), "edges": edges, "hist": hist}

    print("\n2) 每 1000 个请求算一次 p99")
    win = [lat[i:i + 1000] for i in range(0, N, 1000)]
    p99s = [pct(w, 0.99) for w in win]
    print("   " + " ".join(f"{v:.0f}" for v in p99s))
    avg = sum(p99s) / len(p99s)
    print(f"   这 20 个 p99 的平均 {avg:.2f}，最大 {max(p99s):.2f}；"
          f"\n   把 20000 个请求放在一起算的 p99 是 {qs[0.99]:.2f}")
    merged = Histogram("m", BUCKETS)
    for w in win:                            # 每个窗口一个直方图，再相加
        h = Histogram("w", BUCKETS)
        for x in w:
            h.observe(x)
        merged.counts = [a + b for a, b in zip(merged.counts, h.counts)]
        merged.n += h.n
    print(f"   把 20 个窗口的直方图逐桶相加，再估 p99：{merged.quantile(0.99):.2f}"
          f"\n   分位数不能平均，但直方图可以相加")
    out["windows"] = {"p99s": p99s, "avg": avg, "true": qs[0.99],
                      "merged": merged.quantile(0.99)}

    print("\n3) 扇出：页面同时调 N 个后端，等全部回来")
    rng = random.Random(4)
    p99 = qs[0.99]
    rows = []
    print("    N   页面中位数   页面 p99   页面比后端 p99 还慢   理论 1-0.99^N")
    for n in [1, 2, 5, 10, 20, 50, 100]:
        pages = [max(rng.choice(lat) for _ in range(n)) for _ in range(20000)]
        slow = sum(p > p99 for p in pages) / len(pages)
        rows.append([n, pct(pages, 0.5), pct(pages, 0.99), slow, 1 - 0.99 ** n])
        print(f"   {n:3d}   {rows[-1][1]:8.2f}   {rows[-1][2]:8.2f}"
              f"   {slow:16.1%}   {1 - 0.99 ** n:12.1%}")
    print("   N 到 100 时，大多数页面都至少碰上一个后端的“百里挑一”")
    out["fanout"] = rows

    print("\n4) 用直方图估分位数")
    exact = {q: pct(lat, q) for q in [0.5, 0.9, 0.99, 0.999]}
    layouts = [("第 1 节的 11 个桶", BUCKETS),
               ("每桶宽 2 倍", [0.25 * 2 ** k for k in range(12)]),
               ("每桶宽 1.1 倍", [0.25 * 1.1 ** k for k in range(80)])]
    est = {}
    for name, b in layouts:
        h = Histogram(name, b)
        for x in lat:
            h.observe(x)
        errs = {q: h.quantile(q) / exact[q] - 1 for q in exact}
        est[name] = {"n": len(b), "err": {str(q): e for q, e in errs.items()}}
        label = name if "11" in name else f"{name}（{len(b)} 个桶）"
        print(f"   {label}误差 " +
              "  ".join(f"p{q * 100:g} {e:+.0%}" for q, e in errs.items()))
    print("   桶越细越准，但每个桶都是一个要存的计数；按倍数分桶，"
          "\n   相对误差处处差不多")
    out["buckets"] = est

    print("\n5) 对冲请求：超过 t 毫秒还没回来，就向另一个副本再发一次")
    print("   每个请求在第二个副本上也真的处理一遍，两边的延迟配成对")
    hedge = []
    for t_q in [None, 0.9, 0.95, 0.99]:
        t = pct(lat, t_q) if t_q else math.inf
        for mode in (["实测配对", "假设独立"] if t_q else ["实测配对"]):
            res, extra = [], 0
            for a, b in zip(lat, lat_b):
                if a > t:
                    extra += 1
                    b = b if mode == "实测配对" else rng.choice(lat_b)
                    a = min(a, t + b)
                res.append(a)
            name = "不对冲" if t_q is None else f"t = p{t_q * 100:g}，{mode}"
            r = [name, pct(res, 0.5), pct(res, 0.99), pct(res, 0.999), extra / N]
            hedge.append(r)
            print(f"   {pad(name, 22)}p50 {r[1]:5.2f}  p99 {r[2]:6.2f}"
                  f"  p99.9 {r[3]:6.2f}  多发 {r[4]:.1%}")
    same = sum(a > pct(lat, 0.99) and b > pct(lat, 0.99)
               for a, b in zip(lat, lat_b)) / (N / 100)
    print(f"   在第一个副本上进了最慢 1% 的请求，"
          f"换个副本还在最慢 1% 里的占 {same:.0%}：")
    print("   这里的慢主要来自请求本身（bot-7 的文本），换副本也一样慢。"
          "\n   对冲只对和副本有关的慢（某台机器卡顿、排队）有效")
    out["hedge"] = hedge
    out["hedge_same"] = same
    if len(sys.argv) > 1:
        json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False)
    svc.db.close()
    svc_b.db.close()
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
