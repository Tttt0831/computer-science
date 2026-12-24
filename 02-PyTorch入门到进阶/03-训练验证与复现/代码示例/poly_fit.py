"""阶段 03 第 2 章：用多项式拟合看欠拟合与过拟合，再看 L2 正则（岭回归）怎样把过拟合拉回来。
数据：y = sin(2πx) + 噪声，10 个训练点，200 个测试点。"""
import json
import sys

import torch

torch.set_default_dtype(torch.float64)
g = torch.Generator().manual_seed(9)
xtr = (torch.arange(10) + torch.rand(10, generator=g)) / 10      # 10 个训练点，大致均匀地铺在 [0, 1]
ytr = torch.sin(2 * torch.pi * xtr) + 0.25 * torch.randn(10, generator=g)
xte = torch.rand(200, generator=g)                                # 200 个没参与拟合的测试点
yte = torch.sin(2 * torch.pi * xte) + 0.25 * torch.randn(200, generator=g)


def features(x, d):
    t = 2 * x - 1                                    # 先把 x 映射到 [-1, 1]，数值更稳定
    return torch.stack([t ** k for k in range(d + 1)], dim=1)


def fit(d, lam=0.0):
    """最小化 平均平方误差 + lam * ||w||²（不惩罚常数项）。解正规方程。"""
    A = features(xtr, d)
    P = torch.eye(d + 1)
    P[0, 0] = 0
    w = torch.linalg.solve(A.T @ A / len(xtr) + lam * P, A.T @ ytr / len(xtr))
    mse = lambda x, y: ((features(x, d) @ w - y) ** 2).mean().item()
    return w, mse(xtr, ytr), mse(xte, yte)


print("阶数  训练MSE  测试MSE  系数范数")
for d in range(10):
    w, a, b = fit(d)
    print(f"{d:3d}   {a:7.3f}  {b:7.3f}  {w[1:].norm().item():9.1f}")

print("\n9 阶多项式 + L2 正则：")
print("   lam    训练MSE  测试MSE  系数范数")
for lam in [0, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1]:
    w, a, b = fit(9, lam)
    print(f"{lam:7.0e}  {a:7.3f}  {b:7.3f}  {w[1:].norm().item():9.1f}")

if "--json" in sys.argv:
    print(json.dumps({"xtr": [round(v, 4) for v in xtr.tolist()], "ytr": [round(v, 4) for v in ytr.tolist()],
                      "xte": [round(v, 4) for v in xte.tolist()], "yte": [round(v, 4) for v in yte.tolist()]}))
