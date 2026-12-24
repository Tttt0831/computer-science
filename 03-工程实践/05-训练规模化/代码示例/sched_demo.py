"""第 1 章第 2–4 节：用 cluster.py 模拟集群调度。
1) 一个 4 节点的小集群，24 个作业，三种策略各排一遍
2) 排队论：只有单卡作业时，模拟和公式（Erlang C）对得上吗；共用一个大池子和各用各的
3) 时长的波动：平均时长相同，长尾的时长让大家等得更久
4) 真实一些的作业组合（1 到 32 卡），三种策略、两种放置方式，负载从 50% 到 90%"""
import json
import sys
import time

import numpy as np

import cluster as cl


def erlang_c(c, rho, S=1.0):
    """M/M/c 队列：泊松到达，服务时间服从指数分布，c 个服务台。
    返回 (要排队的概率, 平均等待)。"""
    a, term, s = c * rho, 1.0, 1.0
    for k in range(1, c):
        term *= a / k
        s += term
    term *= a / c
    pc = term / (1 - rho)
    p = pc / (s + pc)
    return p, p * S / (c * (1 - rho))


def single_gpu_jobs(n, c, rho, seed, sigma=None):
    """n 个单卡作业，平均时长 1 小时。
    sigma 为 None 时是指数分布，否则是对数正态。"""
    rng = np.random.default_rng(seed)
    if sigma is None:
        rt = rng.exponential(1.0, n)
    else:
        rt = rng.lognormal(-sigma ** 2 / 2, sigma, n)          # 均值为 1
    sub = np.cumsum(rng.exponential(1 / (rho * c), n))
    return [cl.Job(i, float(sub[i]), 1, float(rt[i]), float(rt[i]))
            for i in range(n)]


def mean_wait(jobs, nodes, policy="fifo", placement="pack"):
    js, info = cl.simulate(jobs, nodes, policy, placement)
    return cl.stats(js), info


def pad(s, w):
    """按显示宽度补空格：汉字占两格。"""
    return s + " " * (w - sum(2 if ord(c) > 0x2E80 else 1 for c in s))


def main():
    t0 = time.time()
    out = {}

    print("1) 4 个节点（32 张卡），24 个作业")
    print("   策略      平均等待   全部完成   利用率   32 卡作业等了")
    jobs = cl.workload(24, 1.0, 4, seed=258)
    out["small"] = {"jobs": [[j.id, j.submit, j.gpus, j.runtime, j.limit]
                             for j in jobs]}
    for pol in ["fifo", "greedy", "backfill"]:
        js, info = cl.simulate(jobs, 4, pol)
        w = [j.start - j.submit for j in js]
        out["small"][pol] = [[j.id, j.start, j.end, j.slots] for j in js]
        big = max(js, key=lambda j: (j.gpus, -j.id))
        print(f"   {pol:<9} {np.mean(w):4.2f} 小时  {info['span']:4.1f} 小时"
              f"   {info['util']:4.0%}     {big.start - big.submit:.2f} 小时")

    print("\n2) 只有单卡作业、时长服从指数分布：模拟（20 万个作业 × 3 次）和公式")
    print("   平均等待（单位：作业的平均时长）")
    print("   负载   8 张卡：公式   模拟     128 张卡：公式   模拟")
    loads = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95]
    out["queue"] = {"loads": loads, "c8": [], "c128": []}
    for rho in loads:
        row = []
        for nodes, k in [(1, "c8"), (16, "c128")]:
            f = erlang_c(nodes * 8, rho)[1]
            s = np.mean([mean_wait(single_gpu_jobs(200_000, nodes * 8, rho, seed),
                                   nodes)[0]["wait"] for seed in range(3)])
            out["queue"][k].append([f, float(s)])
            row.append(f"{f:8.3f}  {s:6.3f}")
        print(f"   {rho:4.0%}       {row[0]}            {row[1]}")
    p8, p128 = erlang_c(8, 0.9)[0], erlang_c(128, 0.9)[0]
    print(f"   负载 90% 时，到了要排队的概率：8 张卡 {p8:.0%}，128 张卡 {p128:.0%}")

    print("\n3) 平均时长都是 1 小时，8 张卡，负载 80%：时长波动越大，等得越久")
    out["spread"] = []
    print("   时长的分布      变异系数²   平均等待   95% 的作业等待不超过")
    for name, sig in [("指数分布", None), ("对数正态 σ=1.0", 1.0),
                      ("对数正态 σ=1.5", 1.5), ("对数正态 σ=2.0", 2.0)]:
        st = [mean_wait(single_gpu_jobs(200_000, 8, 0.8, seed, sig), 1)[0]
              for seed in range(3)]
        w, p95 = np.mean([s["wait"] for s in st]), np.mean([s["p95"] for s in st])
        cs2 = 1.0 if sig is None else float(np.exp(sig ** 2) - 1)
        out["spread"].append([name, cs2, float(w), float(p95)])
        print(f"   {pad(name, 16)}{cs2:7.1f}    {w:5.2f} 小时   {p95:9.2f} 小时")

    print("\n4) 16 个节点（128 张卡），作业要 1 到 32 张卡，"
          "每种情况 4000 个作业 × 3 次")
    print("   等待时间（小时）：全部的平均、1~4 卡作业的平均、"
          "32 卡作业的平均和最长")
    print("   负载  策略      放置    全部   1~4卡  32卡  32卡最长  利用率"
          "  卡够却放不下")
    out["mixed"] = []
    for rho in [0.5, 0.7, 0.8, 0.9]:
        for pol, pl in [("fifo", "pack"), ("greedy", "pack"), ("backfill", "pack"),
                        ("backfill", "spread")]:
            rs = []
            for seed in range(3):
                jobs = cl.workload(4000, rho, 16, seed=seed)
                st, info = mean_wait(jobs, 16, pol, pl)
                rs.append([st["wait"], st["wait_small"], st["wait32"], st["max32"],
                           info["util"], info["blocked"]])
            m = np.mean(rs, axis=0)
            out["mixed"].append([rho, pol, pl] + m.tolist())
            print(f"   {rho:4.0%}  {pol:<9} {pl:<6} {m[0]:5.2f} {m[1]:6.2f}"
                  f" {m[2]:6.2f}"
                  f" {m[3]:8.1f}  {m[4]:6.0%}  {m[5]:9.1%}")
    print(f"\n   用时 {time.time() - t0:.0f} 秒")
    if len(sys.argv) > 1:
        json.dump(out, open(sys.argv[1], "w", encoding="utf-8"))


if __name__ == "__main__":
    main()
