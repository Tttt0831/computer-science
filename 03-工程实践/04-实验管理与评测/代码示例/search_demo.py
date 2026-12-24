"""超参数搜索：网格搜索和随机搜索，同样 16 次训练，谁找得更好。
搜索两个超参数：学习率（对数均匀，1e-4 到 1e-1）和 dropout（0 到 0.6）。
先密集扫描一遍画出“地形”，再看两种搜索各自落在哪里。按验证集挑，最后才看测试集。
运行：python search_demo.py [结果.json]      （约 6 分钟）
"""
import json
import sys
import time

import numpy as np

import fmnist as fm

EPOCHS = 2
LR = (1e-4, 1e-1)
DROP = (0.0, 0.6)


def trial(data, lr, drop):
    r = fm.train(data, {"epochs": EPOCHS, "lr": lr, "dropout": drop}, 0, 0)
    return [float(lr), float(drop), float(r["val"].mean()), float(r["test"].mean())]


def best(trials):
    return max(trials, key=lambda t: t[2])


def main():
    t0 = time.time()
    data = fm.load()
    out = {}

    print(f"1) 密集扫描：学习率 12 个值 × dropout 7 个值，每次训练 {EPOCHS} 轮")
    lrs = np.exp(np.linspace(np.log(LR[0]), np.log(LR[1]), 12))
    drops = np.linspace(*DROP, 7)
    dense = [trial(data, lr, d) for lr in lrs for d in drops]
    V = np.array([t[2] for t in dense]).reshape(12, 7)
    b = best(dense)
    print(f"   验证集最好 {b[2]:.2%}：学习率 {b[0]:.1e}，dropout {b[1]:.1f}")
    print(f"   固定 dropout、只改学习率：成绩最多差 "
          f"{np.mean(V.max(0) - V.min(0)):.1%}（7 列的平均）")
    print(f"   固定学习率、只改 dropout：成绩最多差 "
          f"{np.mean(V.max(1) - V.min(1)):.1%}（12 行的平均）")
    out["dense"] = dense
    out["lrs"], out["drops"] = lrs.tolist(), drops.tolist()

    print("\n2) 同样 16 次训练")
    grid = [trial(data, lr, d) for lr in [1e-4, 1e-3, 1e-2, 1e-1]
            for d in [0.0, 0.2, 0.4, 0.6]]
    g = best(grid)
    print(f"   网格 4×4：试了 4 种学习率；验证集最好 {g[2]:.2%}"
          f"（学习率 {g[0]:.0e}，dropout {g[1]:.1f}）")
    out["grid"] = grid
    out["random"] = []
    for rep in range(3):
        rng = np.random.default_rng(rep)
        lr_s = np.exp(rng.uniform(np.log(LR[0]), np.log(LR[1]), 16))
        dr_s = rng.uniform(*DROP, 16)
        rs = [trial(data, lr, d) for lr, d in zip(lr_s, dr_s)]
        r = best(rs)
        out["random"].append(rs)
        print(f"   随机 第 {rep + 1} 次：试了 16 种学习率；验证集最好 {r[2]:.2%}"
              f"（学习率 {r[0]:.1e}，dropout {r[1]:.2f}）")

    print("\n3) 挑出来的那一组，到测试集上")
    cands = [("密集扫描 84 次", dense), ("网格 16 次", grid)]
    cands += [(f"随机 16 次（第 {i + 1} 次）", rs)
              for i, rs in enumerate(out["random"])]
    for name, ts in cands:
        b = best(ts)
        pad = 22 - sum(ord(c) > 127 for c in name)
        print(f"   {name:<{pad}}验证集 {b[2]:.2%}   测试集 {b[3]:.2%}")
    print(f"\n   用时 {time.time() - t0:.0f} 秒")
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False)


if __name__ == "__main__":
    main()
