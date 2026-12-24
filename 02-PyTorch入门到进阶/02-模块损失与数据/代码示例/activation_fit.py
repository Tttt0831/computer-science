"""阶段 02 第 1 章：同样两层网络，有没有激活函数，能拟合的曲线完全不同。"""
import json
import sys
import torch
from torch import nn

torch.manual_seed(0)
x = torch.linspace(-3, 3, 40).unsqueeze(1)               # (40, 1)
y = torch.sin(1.5 * x) + 0.1 * torch.randn_like(x)       # 一条带噪声的正弦曲线


def make(act):
    layers = [nn.Linear(1, 32)]
    if act is not None:
        layers.append(act)
    layers.append(nn.Linear(32, 1))
    return nn.Sequential(*layers)


results = {}
for name, act in [("无激活", None), ("ReLU", nn.ReLU()), ("Tanh", nn.Tanh())]:
    torch.manual_seed(1)
    model = make(act)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)  # 优化器在第 2 章讲
    for step in range(2000):
        loss = ((model(x) - y) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    print(f"{name:5s} 训练 2000 步后的均方误差: {loss.item():.4f}")
    with torch.no_grad():
        grid = torch.linspace(-3, 3, 61).unsqueeze(1)
        results[name] = [round(v, 3) for v in model(grid).squeeze(1).tolist()]

# 两个线性层叠起来，等价于一个线性层
torch.manual_seed(1)
m = make(None)
W = m[1].weight @ m[0].weight                 # (1, 32) @ (32, 1) -> (1, 1)
b = m[1].weight @ m[0].bias + m[1].bias
t = torch.randn(5, 1)
print("无激活的两层 == 一个线性层?", torch.allclose(m(t), t @ W.T + b, atol=1e-6))

if "--json" in sys.argv:                      # 给网页画图用
    print(json.dumps({"x": [round(v, 3) for v in x.squeeze(1).tolist()],
                      "y": [round(v, 3) for v in y.squeeze(1).tolist()], "pred": results}, ensure_ascii=False))
