"""第 3 章第 5 节：模型变宽以后，最好的学习率怎样变。
五种宽度 × 九个学习率，每次都用 50 万个词元训练，层数固定为 3。
拟合结果另存一份到 runs/lr_width_fit.json，给 scaling_demo.py 选学习率。"""
import json
import sys

import numpy as np

import runs
import tinylm

WIDTHS = [16, 32, 64, 128, 256]
LRS = [2.5e-4 * 2 ** k for k in range(9)]
TOKENS = 500_000


def main():
    jobs = [{"E": E, "L": 3, "tokens": TOKENS, "lr": lr}
            for E in WIDTHS for lr in LRS]
    res = runs.run_all(jobs, "runs/lr_width.jsonl")
    grid = np.array([r["val"] for r in res]).reshape(len(WIDTHS), len(LRS))
    print("\n1) 验证集损失（nat/字节）：每行一种宽度，每列一种学习率"
          "（单位 0.001），\n   * 是这一行最好的学习率")
    print("   宽度    参数量 " + "".join(f"{lr * 1e3:>6g} " for lr in LRS))
    best = []
    for i, E in enumerate(WIDTHS):
        j = int(grid[i].argmin())
        best.append(LRS[j])
        cells = "".join(f"{v:>6.3f}" + ("*" if k == j else " ")
                        for k, v in enumerate(grid[i]))
        print(f"   {E:>4} {tinylm.n_params(E, 3):>9,} {cells}")
    # 在最好的点和左右两个邻居上拟合一条抛物线（横轴取对数），估计更准的最优学习率
    est = []
    for i in range(len(WIDTHS)):
        j = min(max(int(grid[i].argmin()), 1), len(LRS) - 2)
        a, b, _ = np.polyfit(np.log(LRS[j - 1:j + 2]), grid[i, j - 1:j + 2], 2)
        est.append(float(np.exp(-b / (2 * a))))
    k, c = np.polyfit(np.log(WIDTHS), np.log(est), 1)
    print("\n2) 在最好的学习率和左右邻居上拟合抛物线，估计最优学习率")
    print("   宽度 " + "   ".join(f"{E} → {lr:.4f}" for E, lr in zip(WIDTHS, est)))
    print(f"   大约正比于 宽度^{k:.2f}：宽度翻倍，最好的学习率变成 {2 ** k:.2f} 倍")
    res = {"widths": WIDTHS, "lrs": LRS, "grid": grid.tolist(), "slope": k,
           "est": est, "coef": [k, c], "N": [tinylm.n_params(E, 3) for E in WIDTHS]}
    json.dump(res, open("runs/lr_width_fit.json", "w"), indent=1)  # 给 scaling_demo
    if len(sys.argv) > 1:
        json.dump(res, open(sys.argv[1], "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
