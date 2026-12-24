"""阶段 02 第 2 章：同一份带离群点的数据，用 MSE 和 L1 损失分别拟合直线。"""
import torch
from torch import nn

x = torch.tensor([0.5, 1.0, 1.4, 2.0, 2.3, 2.9, 3.4, 4.0, 3.0])
y = torch.tensor([8.9, 8.8, 11.8, 13.7, 15.0, 17.5, 18.7, 21.9, 40.0])   # 最后一条是录错的离群点


def fit(loss_fn, steps=5000, lr=0.02):
    model = nn.Linear(1, 1)
    nn.init.zeros_(model.weight); nn.init.zeros_(model.bias)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(steps):
        loss = loss_fn(model(x[:, None]).squeeze(1), y)
        opt.zero_grad(); loss.backward(); opt.step()
    return model.weight.item(), model.bias.item()


for name, fn in [("MSE", nn.MSELoss()), ("L1", nn.L1Loss()), ("Huber", nn.HuberLoss(delta=1.0))]:
    w, b = fit(fn)
    print(f"{name:5s}  运费 ≈ {b:5.2f} + {w:4.2f} × 重量")

# 去掉离群点后，MSE 的结果（第 1 章的最优解）
xs, ys = x[:-1], y[:-1]
A = torch.stack([xs, torch.ones_like(xs)], 1)
sol = torch.linalg.lstsq(A, ys[:, None]).solution.squeeze(1)
print(f"无离群点 MSE  运费 ≈ {sol[1]:5.2f} + {sol[0]:4.2f} × 重量")
