"""阶段 03 第 2 章：模型容量（隐藏层宽度）和训练数据量，谁影响更大？
每个组合训练 3000 步（批大小 128），记录最终的训练准确率和验证准确率。"""
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torchvision import datasets

ROOT = Path(__file__).resolve().parents[2] / "data"
device = "cuda" if torch.cuda.is_available() else "cpu"
ds = datasets.FashionMNIST(ROOT, train=True, download=True)
X = ds.data.float().div(255).sub(0.286).div(0.353).flatten(1).to(device)
Y = ds.targets.to(device)
perm = torch.randperm(len(X), generator=torch.Generator().manual_seed(0)).to(device)
val_idx, pool = perm[:5000], perm[5000:]

WIDTHS = [4, 16, 64, 256, 1024]
SIZES = [500, 2000, 8000, 32000]


def accuracy(model, idx):
    with torch.no_grad():
        return (model(X[idx]).argmax(1) == Y[idx]).float().mean().item()


def run(width, n, steps=3000, bs=128):
    torch.manual_seed(0)
    tr = pool[:n]
    model = nn.Sequential(nn.Linear(784, width), nn.ReLU(), nn.Linear(width, 10)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for step in range(steps):
        b = tr[torch.randint(0, n, (bs,), device=device)]
        loss = F.cross_entropy(model(X[b]), Y[b])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return accuracy(model, tr), accuracy(model, val_idx)


if __name__ == "__main__":
    print("单元格：训练准确率 / 验证准确率")
    print("宽度 \\ 数据量 " + "".join(f"{n:>14d}" for n in SIZES))
    for w in WIDTHS:
        cells = [run(w, n) for n in SIZES]
        print(f"{w:12d} " + "".join(f"   {a:.3f}/{b:.3f}" for a, b in cells))
