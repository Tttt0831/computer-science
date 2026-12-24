"""第 3 章第 1–4 节：规模定律。字节级小 GPT（3 层），
语料是本站的课件、代码和 Python 标准库。
每个计算预算 C 下训练 5 种宽度的模型，词元数 D = C / 6N。每个配置至少试
3 个学习率（lr_width.py 拟合出的最优学习率的 0.5、1、2 倍；最好的落在边上，
就再往外试一个），取验证损失最低的。
1) 更大的模型、更多的数据：固定词元数改大小，固定大小改词元数
2) 同一个预算下，模型太小、太大都不好（IsoFLOP 曲线）；每条曲线的最低点
3) 最优的 N、D 和损失随 C 怎样变：在对数坐标上近似直线
4) 只用前 4 个预算拟合，预测 C = 1e13 的结果，再和真的跑出来的比
在 16 核 CPU 上全部训练约需一个半小时（4 个进程并行），结果存在 runs/scaling.jsonl，
再次运行直接读取。"""
import json
import sys

import numpy as np

import corpus
import fit
import runs
import tinylm

L = 3
BUDGETS = {1e11: [8, 12, 16, 24, 32], 3e11: [12, 16, 24, 32, 48],
           1e12: [16, 24, 32, 48, 64], 3e12: [24, 32, 48, 64, 96],
           1e13: [32, 48, 64, 96, 128]}
FIT = [1e11, 3e11, 1e12, 3e12]          # 拟合用的预算；1e13 留作检验
E_FIX = 32                              # 每个预算都有的宽度：看固定 N、改变 D


def lr_for(E):
    """lr_width.py 的结果：最优学习率 ≈ exp(c) · E^k。"""
    k, c = json.load(open("runs/lr_width_fit.json"))["coef"]
    return float(np.exp(c) * E ** k)


def main():
    # 每个配置先试 0.5、1、2 倍的学习率；最好的落在边上就再往外试，直到落在中间
    mults = {(C, E): [0.5, 1, 2] for C, ws in BUDGETS.items() for E in ws}
    while True:
        jobs = []
        for (C, E), ms in mults.items():
            D = int(C / (6 * tinylm.n_params(E, L)))
            for m in ms:
                lr = round(lr_for(E) * m, 6)
                jobs.append({"E": E, "L": L, "tokens": D, "lr": lr, "C": C, "m": m})
        jobs.sort(key=lambda j: -j["C"] * (1 + j["E"] / 256))  # 大的先跑，更均匀
        res = runs.run_all(jobs, "runs/scaling.jsonl")
        best = {}
        for j, r in zip(jobs, res):
            r["budget"], r["m"] = j["C"], j["m"]
            k = (j["C"], j["E"])
            if k not in best or r["val"] < best[k]["val"]:
                best[k] = r
        grow = False
        for k, r in best.items():
            if r["m"] == max(mults[k]):
                mults[k].append(r["m"] * 2)
                grow = True
            elif r["m"] == min(mults[k]):
                mults[k].append(r["m"] / 2)
                grow = True
        if not grow:
            break
    out = {"budgets": list(BUDGETS), "points": [], "runs": [
        [r["budget"], r["E"], r["N"], r["D"], r["lr"], r["val"]] for r in res]}

    print("\n1) 每个预算、每种宽度的最好结果（学习率是 lr_width.py 规则的几倍）")
    print("   预算 C   宽度   参数量 N     词元数 D   D/N  遍数  学习率  验证损失")
    tr_bytes = len(corpus.load()[0])
    for (C, E), r in sorted(best.items()):
        print(f"   {C:.0e} {E:>4} {r['N']:>10,} {r['D']:>12,}"
              f" {r['D'] / r['N']:>5.0f} {r['D'] / tr_bytes:5.1f}  ×{r['m']:<5g}"
              f"  {r['val']:.3f}")
        out["points"].append([C, E, r["N"], r["D"], r["val"]])

    print("\n2) 每个预算的最低点（在 log N 上拟合抛物线）")
    env = []
    for C in BUDGETS:
        pts = sorted((r["N"], r["val"]) for (c, _), r in best.items() if c == C)
        n_opt, l_opt = fit.vertex(np.log([p[0] for p in pts]), [p[1] for p in pts])
        d_opt = C / (6 * n_opt)
        env.append([C, n_opt, d_opt, l_opt])
        print(f"   C = {C:.0e}：最优 N ≈ {n_opt:>9,.0f}   D ≈ {d_opt:>11,.0f}"
              f"   D/N ≈ {d_opt / n_opt:4.0f}   最低损失 ≈ {l_opt:.3f}")
    out["envelope"] = env

    print("\n3) 只用前 4 个预算拟合")
    e4 = [e for e in env if e[0] in FIT]
    Cs = [e[0] for e in e4]
    aN, kN = fit.powerlaw(Cs, [e[1] for e in e4])
    aD, kD = fit.powerlaw(Cs, [e[2] for e in e4])
    E0, A, alpha = fit.powerlaw_offset(Cs, [e[3] for e in e4])
    print(f"   最优 N ∝ C^{kN:.2f}，最优 D ∝ C^{kD:.2f}（两个指数相加等于 1）")
    print(f"   最低损失 ≈ {E0:.3f} + {A:.3g} × C^(−{alpha:.3f})")
    out["fit"] = {"aN": aN, "kN": kN, "aD": aD, "kD": kD,
                  "E": E0, "A": A, "alpha": alpha}

    print("\n4) 预测 C = 1e13，再和真的跑出来的比")
    C = 1e13
    real = env[-1]
    pn, pl = aN * C ** kN, E0 + A * C ** (-alpha)
    print(f"   预测：最优 N ≈ {pn:,.0f}，最低损失 ≈ {pl:.3f}")
    print(f"   实际：最优 N ≈ {real[1]:,.0f}，最低损失 ≈ {real[3]:.3f}"
          f"（预测差了 {pl - real[3]:+.3f}）")
    a0, k0 = fit.powerlaw(Cs, [e[3] for e in e4])
    print(f"   不带常数项的幂律（损失 ∝ C^k）预测的是 {a0 * C ** k0:.3f}")
    out["predict"] = {"N": pn, "L": pl, "realN": real[1], "realL": real[3]}

    print("\n5) 更大的模型、更多的数据")
    lw = json.load(open("runs/lr_width_fit.json"))
    print("   固定 D = 50 万个词元（lr_width.py，每种宽度取最好的学习率）：")
    for E, N, row in zip(lw["widths"], lw["N"], lw["grid"]):
        print(f"     N = {N:>9,}  损失 {min(row):.3f}")
    print(f"   固定 N = {tinylm.n_params(E_FIX, L):,}（宽度 {E_FIX}），改变 D：")
    fixedN = sorted((r["D"], r["val"]) for (c, e), r in best.items() if e == E_FIX)
    for D, v in fixedN:
        print(f"     D = {D:>9,}  损失 {v:.3f}")
    out["fixedN"] = fixedN
    out["fixedD"] = [[N, min(row)] for N, row in zip(lw["N"], lw["grid"])]
    if len(sys.argv) > 1:
        json.dump(out, open(sys.argv[1], "w", encoding="utf-8"))


if __name__ == "__main__":
    main()
