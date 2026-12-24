"""消融实验：完整的方案由几个改动组成，每次去掉一个，看少了它损失多少；
再从最简单的基线出发，每次只加一个，看它单独能带来多少。
每个配置跑 5 对种子，所有配置用同样的 5 对种子，方便配对比较。
运行：python ablation_demo.py [结果.json]      （约 5 分钟）
"""
import json
import sys
import time

import numpy as np

import fmnist as fm
import stats as st

BASE = {"epochs": 5, "norm": False}
PARTS = {"norm": ("输入标准化", {"norm": True}),
         "deep": ("两层隐藏层", {"layers": 2}),
         "drop": ("dropout 0.2", {"dropout": 0.2}),
         "cos": ("学习率余弦衰减", {"cosine": True})}
SEEDS = range(5)


def run(data, cfg):
    return np.array([fm.train(data, cfg, s, s)["test"].mean() for s in SEEDS])


def show(name, a, ref=None):
    pad = 22 - sum(ord(c) > 127 for c in name)
    line = f"   {name:<{pad}}{a.mean():.2%} ± {a.std(ddof=1):.2%}"
    if ref is not None:
        m, lo, hi = st.mean_ci(a - ref)
        line += f"   差 {m:+.2%} [{lo:+.2%}, {hi:+.2%}]"
    print(line)


def main():
    t0 = time.time()
    data = fm.load()
    full = dict(BASE)
    for _, c in PARTS.values():
        full.update(c)
    out = {"parts": {k: v[0] for k, v in PARTS.items()}}

    print("1) 基线和完整方案（5 对种子的平均 ± 标准差）")
    base, whole = run(data, BASE), run(data, full)
    show("基线（什么都不加）", base)
    show("完整方案（四个都加）", whole, base)
    out["base"], out["full"] = base.tolist(), whole.tolist()

    print("\n2) 从完整方案里每次去掉一个（差 = 去掉之后 − 完整方案）")
    out["minus"] = {}
    for k, (name, c) in PARTS.items():
        cfg = dict(full, **{key: BASE.get(key, fm.BASE[key]) for key in c})
        a = run(data, cfg)
        out["minus"][k] = a.tolist()
        show(("去掉 " if name.isascii() else "去掉") + name, a, whole)

    print("\n3) 从基线出发每次只加一个（差 = 加上之后 − 基线）")
    out["plus"] = {}
    for k, (name, c) in PARTS.items():
        a = run(data, dict(BASE, **c))
        out["plus"][k] = a.tolist()
        show(("只加 " if name.isascii() else "只加") + name, a, base)
    gains = sum(np.mean(out["plus"][k]) - base.mean() for k in PARTS)
    print(f"\n   四个改动单独的提升加起来 {gains:+.2%}，"
          f"一起加上的提升 {whole.mean() - base.mean():+.2%}")
    print(f"   用时 {time.time() - t0:.0f} 秒")
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False)


if __name__ == "__main__":
    main()
