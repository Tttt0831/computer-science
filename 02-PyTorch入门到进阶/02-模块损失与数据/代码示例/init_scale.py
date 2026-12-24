"""阶段 02 第 1 章：初始化的尺度，决定了信号穿过多层之后是消失、爆炸还是保持。"""
import json
import sys
import torch
from torch import nn

DEPTH, WIDTH = 10, 256


def run(init):
    torch.manual_seed(0)
    layers = [nn.Linear(WIDTH, WIDTH) for _ in range(DEPTH)]
    for layer in layers:
        nn.init.zeros_(layer.bias)
        if init == "N(0, 0.01)":
            nn.init.normal_(layer.weight, std=0.01)
        elif init == "N(0, 1)":
            nn.init.normal_(layer.weight, std=1.0)
        elif init == "Kaiming":
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")   # std = sqrt(2 / fan_in)
        # "PyTorch 默认"：保持 nn.Linear 自带的初始化
    h = torch.randn(1000, WIDTH)                  # 1000 个标准正态的输入
    stds = []
    with torch.no_grad():
        for layer in layers:
            h = torch.relu(layer(h))
            stds.append(h.std().item())
    return stds


res = {}
for init in ["N(0, 0.01)", "N(0, 1)", "PyTorch 默认", "Kaiming"]:
    res[init] = run(init)
    s = res[init]
    print(f"{init:12s} 第 1 层 {s[0]:.3g}   第 5 层 {s[4]:.3g}   第 10 层 {s[9]:.3g}")

if "--json" in sys.argv:
    print(json.dumps({k: [float(f"{v:.4g}") for v in s] for k, s in res.items()}, ensure_ascii=False))
