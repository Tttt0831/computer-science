"""阶段 03 第 1 章：几种典型的训练曲线是怎样产生的。
同一个数据集（FashionMNIST），只改一个设置，各训练 30 个 epoch，记录训练损失和验证损失。"""
import json
import sys
from pathlib import Path

import torch
from torch import nn
from torchvision import datasets

ROOT = Path(__file__).resolve().parents[2] / "data"
device = "cuda" if torch.cuda.is_available() else "cpu"

ds = datasets.FashionMNIST(ROOT, train=True, download=True)
X = ds.data.float().div(255).sub(0.286).div(0.353).reshape(-1, 784).to(device)
Y = ds.targets.to(device)
g = torch.Generator().manual_seed(0)
perm = torch.randperm(len(X), generator=g).to(device)
val_idx, train_idx = perm[:5000], perm[5000:]


def mlp(h):
    return nn.Sequential(nn.Linear(784, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 10)).to(device)


def run(name, n_train, hidden, lr, epochs=30, bs=128):
    torch.manual_seed(0)
    model, loss_fn = mlp(hidden), nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    idx = train_idx[:n_train]
    tr, va = [], []
    for epoch in range(epochs):
        model.train()
        order = idx[torch.randperm(len(idx), device=device)]
        tot = 0.0
        for k in range(0, len(order), bs):
            b = order[k:k + bs]
            loss = loss_fn(model(X[b]), Y[b])
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(b)
        model.eval()
        with torch.no_grad():
            vl = loss_fn(model(X[val_idx]), Y[val_idx]).item()
        tr.append(round(tot / len(idx), 4)); va.append(round(vl, 4))
    print(f"{name:8s} 训练损失 {tr[0]:.3f} → {tr[-1]:.3f}   验证损失 {va[0]:.3f} → 最低 {min(va):.3f}（第 {va.index(min(va)) + 1} 个 epoch）→ {va[-1]:.3f}")
    return {"train": tr, "val": va}


res = {
    "基准": run("基准", 55000, 256, 1e-3),            # 全部训练数据、隐藏层 256
    "过拟合": run("过拟合", 2000, 1024, 1e-3),          # 只用 2000 条训练数据、模型更大
    "学习率太大": run("学习率太大", 55000, 256, 5e-2),
    "学习率太小": run("学习率太小", 55000, 256, 1e-6),
}
if "--json" in sys.argv:
    print(json.dumps(res, ensure_ascii=False))
