"""阶段 04 第 1 章：参数量差不多的 MLP 和 CNN，在 FashionMNIST 上比一比。
1) 逐层打印 CNN 的输出形状；
2) 各训练 8 个 epoch，比较测试准确率；
3) 把测试图片向右平移 0~4 个像素，看谁更稳。"""
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torchvision import datasets

ROOT = Path(__file__).resolve().parents[2] / "data"
device = "cuda" if torch.cuda.is_available() else "cpu"
MEAN, STD = 0.286, 0.353


def load(train):
    ds = datasets.FashionMNIST(ROOT, train=train, download=True)
    return ds.data.float().div(255).sub(MEAN).div(STD).unsqueeze(1).to(device), ds.targets.to(device)


Xtr, Ytr = load(True)
Xte, Yte = load(False)


def mlp():
    return nn.Sequential(nn.Flatten(), nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 10))


def block(cin, cout):
    return [nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU()]


def cnn():
    return nn.Sequential(
        *block(1, 32), *block(32, 32), nn.MaxPool2d(2),        # 28×28 → 14×14
        *block(32, 64), *block(64, 64), nn.MaxPool2d(2),       # 14×14 → 7×7
        *block(64, 128), nn.AdaptiveAvgPool2d(1),              # 7×7 → 1×1（全局平均池化）
        nn.Flatten(), nn.Linear(128, 10))


def train(model, epochs=8, bs=128):
    torch.manual_seed(0)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    t0 = time.time()
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr), device=device)
        for k in range(0, len(perm), bs):
            b = perm[k:k + bs]
            loss = F.cross_entropy(model(Xtr[b]), Ytr[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
    if device == "cuda":
        torch.cuda.synchronize()
    return time.time() - t0


@torch.no_grad()
def accuracy(model, X):
    model.eval()
    return sum((model(X[k:k + 1000]).argmax(1) == Yte[k:k + 1000]).sum().item() for k in range(0, len(X), 1000)) / len(X)


def shift_right(X, d):
    """整体右移 d 个像素，左边空出来的地方填背景（像素值 0 归一化后的值）。"""
    if d == 0:
        return X
    out = torch.full_like(X, (0 - MEAN) / STD)
    out[..., d:] = X[..., :-d]
    return out


if __name__ == "__main__":
    torch.manual_seed(0)
    c = cnn().to(device)
    print("CNN 逐层输出形状（输入 1 张 1×28×28 的图）：")
    h = torch.zeros(1, 1, 28, 28, device=device)
    for layer in c:
        h = layer(h)
        if isinstance(layer, (nn.Conv2d, nn.MaxPool2d, nn.AdaptiveAvgPool2d, nn.Linear)):
            n = sum(p.numel() for p in layer.parameters())
            print(f"  {layer.__class__.__name__:18s} → {str(tuple(h.shape[1:])):14s} 参数 {n:7,}")

    torch.manual_seed(0)
    m = mlp().to(device)
    res = {}
    for name, model in [("MLP", m), ("CNN", c)]:
        sec = train(model)
        n = sum(p.numel() for p in model.parameters())
        accs = [accuracy(model, shift_right(Xte, d)) for d in range(5)]
        res[name] = accs
        print(f"\n{name}：参数 {n:,}，训练 8 个 epoch 用时 {sec:.0f} 秒，测试准确率 {accs[0]:.4f}")
        print("  右移 0~4 像素后的准确率：", "  ".join(f"{a:.4f}" for a in accs))
    if "--json" in sys.argv:
        print(json.dumps(res))
