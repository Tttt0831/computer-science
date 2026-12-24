"""阶段 03 第 2 章：只有 2000 条训练数据时，比较几种正则化手段。
模型：784-1024-1024-10 的 MLP，AdamW lr=1e-3，每种设置训练 60 个 epoch。
运行：python regularize.py          # 主对比 + 权重衰减扫描 + Dropout 扫描 + 增强强度
      python regularize.py --json   # 额外输出曲线数据（网页里的图用的就是它）"""
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torchvision import datasets

ROOT = Path(__file__).resolve().parents[2] / "data"
device = "cuda" if torch.cuda.is_available() else "cpu"
ds = datasets.FashionMNIST(ROOT, train=True, download=True)
X = ds.data.float().div(255).sub(0.286).div(0.353).unsqueeze(1).to(device)   # (60000, 1, 28, 28)
Y = ds.targets.to(device)
perm = torch.randperm(len(X), generator=torch.Generator().manual_seed(0)).to(device)
val_idx, train_idx = perm[:5000], perm[5000:7000]                              # 只用 2000 条训练


def make(dropout=0.0, h=1024):
    layers = [nn.Flatten()]
    for i, o in [(784, h), (h, h)]:
        layers += [nn.Linear(i, o), nn.ReLU()]
        if dropout:
            layers.append(nn.Dropout(dropout))
    layers.append(nn.Linear(h, 10))
    return nn.Sequential(*layers).to(device)


def augment(x, max_shift=1):
    """一半概率左右翻转，再随机平移最多 max_shift 个像素。
    （torchvision 的 RandomHorizontalFlip / RandomAffine 作用于单张图；这里在 GPU 上对整批逐张处理。）"""
    n = len(x)
    flip = torch.rand(n, device=device) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    if max_shift == 0:
        return x
    theta = torch.zeros(n, 2, 3, device=device)
    theta[:, 0, 0] = theta[:, 1, 1] = 1
    theta[:, :, 2] = torch.randint(-max_shift, max_shift + 1, (n, 2), device=device) * 2 / 28  # 整数像素
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, padding_mode="border", align_corners=False)


def run(name, dropout=0.0, wd=0.0, shift=None, epochs=60, bs=128):
    torch.manual_seed(0)
    model = make(dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=wd)
    tl, vl, va = [], [], []
    for epoch in range(epochs):
        model.train()
        order = train_idx[torch.randperm(len(train_idx), device=device)]
        tot = 0.0
        for k in range(0, len(order), bs):
            b = order[k:k + bs]
            xb = X[b] if shift is None else augment(X[b], shift)
            loss = F.cross_entropy(model(xb), Y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        model.eval()
        with torch.no_grad():
            out = model(X[val_idx])
            vl.append(round(F.cross_entropy(out, Y[val_idx]).item(), 4))
            va.append(round((out.argmax(1) == Y[val_idx]).float().mean().item(), 4))
        tl.append(round(tot / len(order), 4))
    wnorm = torch.cat([p.flatten() for p in model.parameters() if p.dim() > 1]).norm().item()
    best = min(range(epochs), key=lambda i: vl[i])
    print(f"{name:6s} 训练损失 {tl[-1]:.3f} | 验证损失 最低 {vl[best]:.3f}(第{best + 1:2d}轮)"
          f" 最终 {vl[-1]:.3f} | 准确率 {va[-1]:.3f} | 权重范数 {wnorm:4.1f}")
    return {"train": tl, "val_loss": vl, "val_acc": va, "wnorm": round(wnorm, 1)}


if __name__ == "__main__":
    print("== 主对比 ==")
    main = {
        "不加正则化": run("不加正则化"),
        "权重衰减": run("权重衰减", wd=2.0),
        "Dropout": run("Dropout", dropout=0.5),
        "数据增强": run("数据增强", shift=1),
        "三者一起": run("三者一起", wd=2.0, dropout=0.5, shift=1),
    }
    print("== 权重衰减强度 ==")
    for wd in [0.05, 0.5, 5.0]:
        run(f"wd={wd}", wd=wd)
    print("== Dropout 概率 ==")
    for p in [0.2, 0.8]:
        run(f"p={p}", dropout=p)
    print("== 增强强度（都含随机翻转）==")
    for s in [0, 3]:
        run(f"平移±{s}", shift=s)
    if "--json" in sys.argv:
        print(json.dumps(main, ensure_ascii=False))
