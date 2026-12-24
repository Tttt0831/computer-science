"""第 3 章第 4 节：负载越高，延迟越陡。
4 个工作线程，每个请求平均占 10 毫秒左右（指数分布），满负荷每秒约 400 个。
1) 负载从 10% 加到 95%，每档 8 秒，测中位数和 p99，和 M/M/c 排队公式比
2) 平均耗时一样、负载都是 80%，耗时的波动不同，排队差多少
3) 超过容量：110% 的负载持续 8 秒，队列和延迟随时间怎样变，停下以后多久消化完
4) 测量的坑：服务卡住 1 秒时，“发一个、等它回来、再发下一个”的压测工具看到什么"""
import json
import math
import random
import sys
import threading
import time

from queue_lab import Pool, clock, count_arrivals, fixed_mean, open_loop, pct

C, S = 4, 0.010


def erlang_c(c, a):
    """M/M/c：到达的请求要排队的概率。a = 到达率 / 单个线程的处理率。"""
    s = sum(a ** k / math.factorial(k) for k in range(c))
    top = a ** c / math.factorial(c) * c / (c - a)
    return top / (s + top)


def mmc_quantile(q, c, lam, mu):
    """M/M/c 的响应时间（排队 + 处理）的分位数，二分法解 P(T > t) = 1 - q。"""
    pc, th = erlang_c(c, lam / mu), c * mu - lam

    def tail(t):
        if abs(th - mu) < 1e-9:
            return ((1 - pc) * math.exp(-mu * t) +
                    pc * (1 + mu * t) * math.exp(-mu * t))
        return ((1 - pc) * math.exp(-mu * t) +
                pc * (th * math.exp(-mu * t) - mu * math.exp(-th * t)) / (th - mu))
    lo, hi = 0.0, 100 / min(mu, th)
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if tail(mid) > 1 - q else (lo, mid)
    return lo


def run(rate, dur, service, seed, **kw):
    pool = Pool(C, **kw)
    t0 = open_loop(pool, rate, dur, service, random.Random(seed))
    pool.drain()
    pool.close()
    return pool.records, t0


def main():
    out = {}
    rng = random.Random(0)
    expo = lambda: rng.expovariate(1 / S)                 # noqa: E731
    recs, _ = run(100, 4, expo, 1)                         # 先测每个请求实际占多久
    # 要求的耗时是随机的，几百个样本的均值本身就有几个百分点的误差；
    # 所以只量“实际比要求多出多少”，再加回要求的均值
    s_real = S + sum(r["end"] - r["start"] - r["svc"] for r in recs) / len(recs)
    cap = C / s_real
    print(f"每个请求平均实际占用 {s_real * 1e3:.2f} 毫秒，"
          f"{C} 个线程，满负荷每秒 {cap:.0f} 个请求")
    out["s_real"], out["cap"] = s_real, cap

    print("\n1) 负载 vs 延迟（毫秒），每档 8 秒")
    print("   目标负载  实际负载  每秒请求  中位数    p99    公式中位数  公式 p99")
    rows = []
    for rho in [0.1, 0.3, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95]:
        recs, _ = run(rho * cap, 8, expo, int(rho * 100))
        lat = [r["end"] - r["arr"] for r in recs]
        lam = len(recs) / 8                                # 实际到达率
        s_run = sum(r["end"] - r["start"] for r in recs) / len(recs)
        util = lam * s_run / C                             # 实际负载
        th50, th99 = (mmc_quantile(q, C, lam, 1 / s_run) for q in (0.5, 0.99))
        rows.append([rho, util, lam, pct(lat, 0.5), pct(lat, 0.99), th50, th99])
        p50, p99 = pct(lat, 0.5) * 1e3, pct(lat, 0.99) * 1e3
        print(f"   {rho:6.0%}   {util:7.0%}   {lam:7.0f}  {p50:6.1f}  {p99:6.1f}"
              f"   {th50 * 1e3:9.1f}  {th99 * 1e3:8.1f}")
    p99 = {r[0]: r[4] * 1e3 for r in rows}
    print(f"   p99：负载 10% → 80% 涨了 {p99[0.8] - p99[0.1]:.0f} 毫秒，"
          f"80% → 95% 又涨了 {p99[0.95] - p99[0.8]:.0f} 毫秒"
          "\n   公式假设耗时是指数分布；“实际负载”用每档实测的到达率和耗时算")
    out["sweep"] = rows

    print("\n2) 负载 80%，平均耗时相同，波动不同，每种 12 秒")
    # 控制变量：三种情况用同一串到达时刻；耗时先按各自的分布抽，
    # 再整体缩放，让实际用到的这些耗时的均值正好是 S
    n_arr = count_arrivals(0.8 * cap, 12, 50)
    kinds = [("每个都一样", lambda: S),
             ("指数分布", expo),
             ("九成很快，一成很慢",
              lambda: 0.5 * S if rng.random() < 0.9 else 5.5 * S)]
    var = []
    print("   " + pad("耗时的分布（毫秒）", 20)
          + "实际负载  平均耗时  波动  平均排队    p99")
    for name, gen in kinds:
        recs, _ = run(0.8 * cap, 12, fixed_mean(gen, n_arr, S), 50)
        svc = [r["end"] - r["start"] for r in recs]
        m = sum(svc) / len(svc)
        scv = sum((x - m) ** 2 for x in svc) / len(svc) / m ** 2
        util = len(recs) / 12 * m / C
        wait = [r["start"] - r["arr"] for r in recs]
        lat = [r["end"] - r["arr"] for r in recs]
        var.append([name, m, scv, sum(wait) / len(wait), pct(lat, 0.99), util])
        print(f"   {pad(name, 20)}{util:>8.0%}  {m * 1e3:>8.1f}  {scv:>4.2f}  "
              f"{var[-1][3] * 1e3:>8.1f}  {var[-1][4] * 1e3:>5.1f}")
    ref = var[1]
    print("   “波动”是耗时的方差除以均值的平方。以指数分布为 1，平均排队之比 " +
          " : ".join(f"{v[3] / ref[3]:.2f}" for v in var) +
          "\n   排队论的近似公式（排队时间正比于 (1 + 波动) / 2）给出 " +
          " : ".join(f"{(1 + v[2]) / (1 + ref[2]):.2f}" for v in var))
    out["variability"] = var

    print("\n3) 110% 的负载持续 8 秒，然后停止")
    recs, t0 = run(1.1 * cap, 8, expo, 70)
    t_end = max(r["end"] for r in recs)
    series = []
    for k in range(int((t_end - t0) / 0.5) + 2):
        x = t0 + k * 0.5
        n_in = sum(r["arr"] <= x < r["end"] for r in recs)
        arrived = [r["end"] - r["arr"] for r in recs if x - 0.5 <= r["arr"] < x]
        avg = sum(arrived) / len(arrived) if arrived else None
        series.append([k * 0.5, n_in, avg])
    for t, n_in, lat in series[::4]:
        tail = f"，这半秒到达的请求平均等 {lat * 1e3:.0f} 毫秒" if lat else ""
        print(f"   第 {t:4.1f} 秒：系统里有 {n_in:4d} 个请求{tail}")
    print(f"   第 8 秒停止发送，又过了 {t_end - t0 - 8:.1f} 秒才处理完；"
          f"\n   超过容量时，队列每秒多出约 {0.1 * cap:.0f} 个，"
          "延迟一直涨，不会稳定")
    out["overload"] = series

    print("\n4) 服务在第 4 秒卡住 1 秒；三种方式测出的延迟")
    co = {}
    ways = ["发一个等一个，从发出算", "发一个等一个，从计划时刻算",
            "按计划时刻发，不等"]
    for name in ways:
        pool = Pool(C)
        t0 = clock()
        pool.stall_until = 0.0
        timer = threading.Timer(
            4.0, lambda p=pool: setattr(p, "stall_until", clock() + 1.0))
        timer.start()
        lat = []
        if name.startswith("发一个等一个"):
            for i in range(500):                           # 计划每 20 毫秒发一个
                plan = t0 + i * 0.02
                if clock() < plan:
                    time.sleep(plan - clock())
                sent, ev = clock(), threading.Event()
                rec = pool.submit(sent, expo(), ev)
                ev.wait()
                lat.append(rec["end"] - (sent if "发出" in name else plan))
        else:
            open_loop(pool, 50, 10, expo, random.Random(80), t0)
            pool.drain()
            lat = [r["end"] - r["arr"] for r in pool.records]
        pool.close()
        slow = sum(x > 0.1 for x in lat)
        co[name] = [len(lat), pct(lat, 0.5), pct(lat, 0.99), max(lat), slow]
        print(f"   {pad(name, 26)}{len(lat):4d} 个样本  "
              f"p50 {pct(lat, 0.5) * 1e3:5.1f}  p99 {pct(lat, 0.99) * 1e3:6.1f}  "
              f"超过 100 毫秒的 {slow}")
    print("   第一种只记下了 1 个慢请求：卡住的那一秒里它没有发请求，"
          "\n   本该在这一秒发出的 50 个请求根本没被测到")
    out["omission"] = co
    if len(sys.argv) > 1:
        json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False)


def pad(s, w):
    """按显示宽度补空格：汉字占两格。"""
    return s + " " * (w - sum(2 if ord(c) > 0x2E80 else 1 for c in s))


if __name__ == "__main__":
    main()
