"""第 2 章第 1、3 节：规模越大，故障越常见；检查点该多久存一次。
故障率取自 Llama 3 论文公布的数字：16384 张 H100 训练的 54 天里，意外中断 419 次。
假设每张卡的故障相互独立、都服从指数分布（没有“老化”），
一张卡坏了，整个作业就要停下来。"""
import json
import math
import sys

import numpy as np

DAYS, GPUS, FAILS = 54, 16384, 419
JOB_MTBF = DAYS * 24 / FAILS                  # 整个作业平均多少小时中断一次
GPU_MTBF = JOB_MTBF * GPUS                    # 折算到每张卡


def run_job(work, tau, delta, restart, mtbf, rng):
    """模拟一次训练：每算 tau 小时存一次检查点（耗时 delta），
    故障后花 restart 小时重启，从最近的检查点接着算。
    返回墙钟时间（小时）和故障次数。"""
    t, done, fails = 0.0, 0.0, 0
    while done < work:
        seg = min(tau, work - done)
        need = seg + (delta if done + seg < work else 0.0)
        f = rng.exponential(mtbf)       # 指数分布没有记忆：每一段重新抽下一次故障
        if f >= need:
            t += need
            done += seg
        else:
            t += f + restart
            fails += 1
    return t, fails


def approx_eff(tau, delta, restart, mtbf):
    """一阶近似：浪费 ≈ 存盘 delta/tau + 平均丢半个间隔 tau/(2M) + 重启 R/M。"""
    return 1 / (1 + delta / tau + (tau / 2 + restart) / mtbf)


def main():
    out = {"job_mtbf": JOB_MTBF, "gpu_mtbf": GPU_MTBF}
    print(f"1) Llama 3：{GPUS} 张卡 {DAYS} 天意外中断 {FAILS} 次"
          f" → 平均 {JOB_MTBF:.2f} 小时一次")
    print(f"   折算到每张卡：平均 {GPU_MTBF:,.0f} 小时"
          f"（{GPU_MTBF / 24 / 365:.1f} 年）坏一次")
    rng = np.random.default_rng(0)
    rows = []
    print("   卡数     作业平均多久中断一次   连续 1 天不中断的概率   模拟 1000 次")
    for n in [8, 64, 512, 4096, 16384, 100000]:
        m = GPU_MTBF / n
        p = math.exp(-24 / m)
        sim = None
        if n <= 16384:            # 每张卡抽一个故障时刻，最早的就是作业中断的时刻
            sim = np.mean(rng.exponential(GPU_MTBF, (1000, n)).min(1) > 24)
        rows.append([n, m, p, None if sim is None else float(sim)])
        pct = lambda v: f"{v:8.1%}" if v >= 0.01 else f"{v:8.2%}"
        s = pct(sim) if sim is not None else "       -"
        show = f"{m / 24:7.1f} 天" if m > 48 else f"{m:7.2f} 小时"
        print(f"   {n:>6}       {show:>12}             {pct(p)}             {s}")
    out["scale"] = rows

    print("\n2) 30 天的训练量，16384 张卡；存一次检查点 2 分钟，故障后重启 10 分钟")
    work, delta, restart, M = 30 * 24, 2 / 60, 10 / 60, JOB_MTBF
    young = math.sqrt(2 * delta * M)
    taus = [1 / 12, 1 / 6, 0.25, 1 / 3, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6]
    sims = []
    print("   间隔        墙钟时间    有效占比   近似公式   平均故障次数")
    for tau in taus:
        r = [run_job(work, tau, delta, restart, M, np.random.default_rng(i))
             for i in range(200)]
        wall = np.mean([x[0] for x in r])
        ap = approx_eff(tau, delta, restart, M)
        sims.append([tau, work / wall, ap])
        print(f"   {tau * 60:5.0f} 分钟  {wall / 24:7.2f} 天   {work / wall:7.1%}"
              f"   {ap:7.1%}   {np.mean([x[1] for x in r]):8.0f}")
    best = max(sims, key=lambda s: s[1])
    print(f"   模拟里最好的间隔：{best[0] * 60:.0f} 分钟；"
          f"Young 公式 √(2·存盘时间·MTBF) = {young * 60:.0f} 分钟")
    out["interval"] = {"work": work, "delta": delta, "restart": restart, "M": M,
                       "young": young, "sims": sims}

    print("\n3) 存检查点更快（异步存，训练只停 10 秒）：最好的间隔和有效占比")
    out["fast"] = []
    for d_label, d in [("2 分钟", 2 / 60), ("10 秒", 10 / 3600)]:
        y = math.sqrt(2 * d * M)
        r = [run_job(work, y, d, restart, M, np.random.default_rng(i))
             for i in range(200)]
        eff = work / np.mean([x[0] for x in r])
        out["fast"].append([d_label, y, eff])
        print(f"   存一次 {d_label:<6} 最好的间隔 {y * 60:5.1f} 分钟"
              f"   有效占比 {eff:.1%}")
    if len(sys.argv) > 1:
        json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False)


if __name__ == "__main__":
    main()
