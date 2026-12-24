"""阶段 03 第 2 章：批归一化（BatchNorm）。
1) 手算一遍 BatchNorm1d，和 PyTorch 的结果对比；
2) 10 层的深 MLP，有无 BN 的训练速度；
3) 忘了 model.eval() 会怎样。"""
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torchvision import datasets

# ---------- 1) 手算 ----------
x = torch.tensor([[1.0, 50.0], [2.0, 70.0], [3.0, 60.0], [6.0, 100.0]])   # 4 个样本，2 个特征
mean = x.mean(0)
var = x.var(0, unbiased=False)                     # 训练时用有偏方差（除以 N）
x_hat = (x - mean) / torch.sqrt(var + 1e-5)
bn = nn.BatchNorm1d(2)                             # γ 初始为 1，β 初始为 0
y = bn(x)                                          # 新建的模块默认处于训练模式
fmt = lambda t: "[" + ", ".join("[" + ", ".join(f"{v:6.3f}" for v in row) + "]" for row in t.tolist()) + "]"
print("批均值", mean.tolist(), " 批方差", var.tolist())
print("手算   ", fmt(x_hat))
print("PyTorch", fmt(y.detach()))
print("running_mean 更新为", [round(v, 3) for v in bn.running_mean.tolist()], "（0.9 × 0 + 0.1 × 批均值）")

# ---------- 2) 深网络训练速度 ----------
ROOT = Path(__file__).resolve().parents[2] / "data"
device = "cuda" if torch.cuda.is_available() else "cpu"
ds = datasets.FashionMNIST(ROOT, train=True, download=True)
X = ds.data.float().div(255).sub(0.286).div(0.353).flatten(1).to(device)
Y = ds.targets.to(device)
perm = torch.randperm(len(X), generator=torch.Generator().manual_seed(0)).to(device)
val_idx, train_idx = perm[:5000], perm[5000:]


def deep_mlp(bn, depth=10, h=256):
    layers, d = [], 784
    for _ in range(depth):
        layers.append(nn.Linear(d, h))
        if bn:
            layers.append(nn.BatchNorm1d(h))
        layers.append(nn.ReLU())
        d = h
    layers.append(nn.Linear(d, 10))
    return nn.Sequential(*layers).to(device)


def train(bn, lr, steps=1000, bs=128, every=20):
    torch.manual_seed(0)
    model = deep_mlp(bn)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    curve, acc_sum = [], 0.0
    for step in range(1, steps + 1):
        b = train_idx[torch.randint(0, len(train_idx), (bs,), device=device)]
        loss = F.cross_entropy(model(X[b]), Y[b])
        opt.zero_grad()
        loss.backward()
        opt.step()
        acc_sum += loss.item()
        if step % every == 0:
            curve.append(round(acc_sum / every, 4))      # 每 20 步取一次平均损失
            acc_sum = 0.0
    model.eval()
    with torch.no_grad():
        acc = (model(X[val_idx]).argmax(1) == Y[val_idx]).float().mean().item()
    return model, curve, acc


curves = {}
for name, bn_on, lr in [("无 BN, lr=0.01", False, 0.01), ("有 BN, lr=0.01", True, 0.01),
                        ("无 BN, lr=0.1", False, 0.1), ("有 BN, lr=0.1", True, 0.1)]:
    model, c, acc = train(bn_on, lr)
    curves[name] = c
    print(f"{name:14s} 第 100 步损失 {c[4]:.3f}  第 1000 步损失 {c[-1]:.3f}  验证准确率 {acc:.3f}")
    if name == "有 BN, lr=0.1":
        bn_model = model

# ---------- 3) 忘了 model.eval() ----------
def val_acc(model, train_mode, bs):
    model.train(train_mode)
    correct = 0
    with torch.no_grad():
        for k in range(0, len(val_idx), bs):
            b = val_idx[k:k + bs]
            correct += (model(X[b]).argmax(1) == Y[b]).sum().item()
    return correct / len(val_idx)


state = {k: v.clone() for k, v in bn_model.state_dict().items()}
for mode, bs in [(False, 500), (False, 2), (True, 500), (True, 32), (True, 2)]:
    bn_model.load_state_dict(state)                 # 训练模式会改写 running 统计量，每次先复原
    print(f"{'train()' if mode else 'eval() '} 批大小 {bs:3d}：验证准确率 {val_acc(bn_model, mode, bs):.3f}")

if "--json" in sys.argv:
    print(json.dumps(curves, ensure_ascii=False))
