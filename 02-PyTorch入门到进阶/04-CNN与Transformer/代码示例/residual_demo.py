"""阶段 04 第 1 章：残差连接。
同样是 41 层卷积，“普通堆叠”和“残差块”训练起来差多少？再拿一个 5 层的浅网络作参照。
所有卷积层都带 BatchNorm，排除初始化和尺度问题，只看残差连接本身的作用。"""
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torchvision import datasets

ROOT = Path(__file__).resolve().parents[2] / "data"
device = "cuda" if torch.cuda.is_available() else "cpu"


def load(train):
    ds = datasets.FashionMNIST(ROOT, train=train, download=True)
    return ds.data.float().div(255).sub(0.286).div(0.353).unsqueeze(1).to(device), ds.targets.to(device)


Xtr, Ytr = load(True)
Xte, Yte = load(False)


def conv_bn(c):
    return nn.Sequential(nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c))


class PlainBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.a, self.b = conv_bn(c), conv_bn(c)

    def forward(self, x):
        return F.relu(self.b(F.relu(self.a(x))))


class ResBlock(PlainBlock):
    def forward(self, x):
        return F.relu(x + self.b(F.relu(self.a(x))))       # 唯一的区别：把输入 x 加回来


def net(block, n_blocks, c=32):
    return nn.Sequential(
        nn.Conv2d(1, c, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(),   # 28×28 → 14×14
        *[block(c) for _ in range(n_blocks)],
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(c, 10)).to(device)


def first_layer_grad(model):
    """初始化后，对一批数据做一次反向传播，看第一层卷积权重的梯度有多大。"""
    loss = F.cross_entropy(model(Xtr[:256]), Ytr[:256])
    model.zero_grad()
    loss.backward()
    g = model[0].weight.grad.norm().item()
    model.zero_grad()
    return g


def train(model, epochs=2, bs=128, every=20):
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    curve, run = [], 0.0
    step = 0
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr), device=device)
        for k in range(0, len(perm) - bs + 1, bs):
            b = perm[k:k + bs]
            loss = F.cross_entropy(model(Xtr[b]), Ytr[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            run += loss.item()
            step += 1
            if step % every == 0:
                curve.append(round(run / every, 4))
                run = 0.0
    model.eval()
    with torch.no_grad():
        acc = sum((model(Xte[k:k + 1000]).argmax(1) == Yte[k:k + 1000]).sum().item() for k in range(0, len(Xte), 1000)) / len(Xte)
    return curve, acc


curves = {}
for name, block, n in [("浅层 5 层", PlainBlock, 2), ("普通 41 层", PlainBlock, 20), ("残差 41 层", ResBlock, 20)]:
    torch.manual_seed(0)
    model = net(block, n)
    g = first_layer_grad(model)
    c, acc = train(model)
    curves[name] = c
    print(f"{name}：初始第一层梯度范数 {g:.4f}；第 100 步损失 {c[4]:.3f}，第 900 步 {c[44]:.3f}；测试准确率 {acc:.4f}")
if "--json" in sys.argv:
    print(json.dumps(curves, ensure_ascii=False))
