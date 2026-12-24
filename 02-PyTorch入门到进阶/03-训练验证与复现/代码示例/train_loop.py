"""阶段 03 第 1 章：一个完整的训练循环——FashionMNIST 上的 MLP，带验证、指标和训练记录。
第一次运行会把 FashionMNIST（约 30 MB）下载到 02-PyTorch入门到进阶/data/。"""
import json
import sys
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, random_split
from torchvision import datasets

ROOT = Path(__file__).resolve().parents[2] / "data"
CLASSES = ["T恤", "裤子", "套头衫", "连衣裙", "外套", "凉鞋", "衬衫", "运动鞋", "包", "短靴"]
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)


def load(train):
    ds = datasets.FashionMNIST(ROOT, train=train, download=True)
    x = ds.data.float().div(255).sub(0.286).div(0.353).unsqueeze(1)   # (N, 1, 28, 28)，用训练集的均值和标准差归一化
    return TensorDataset(x, ds.targets)


full = load(train=True)
train_ds, val_ds = random_split(full, [55000, 5000], generator=torch.Generator().manual_seed(0))
test_ds = load(train=False)
train_dl = DataLoader(train_ds, batch_size=128, shuffle=True)
val_dl = DataLoader(val_ds, batch_size=512)
test_dl = DataLoader(test_ds, batch_size=512)

model = nn.Sequential(nn.Flatten(), nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 10)).to(device)
loss_fn = nn.CrossEntropyLoss()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)


def evaluate(dl):
    model.eval()                                    # 切换到评估模式
    total, correct, loss_sum = 0, 0, 0.0
    with torch.no_grad():                           # 不需要梯度
        for x, y in dl:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss_sum += loss_fn(logits, y).item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            total += len(y)
    model.train()                                   # 别忘了切回训练模式
    return loss_sum / total, correct / total


hist = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
print(f"设备 {device}；训练 {len(train_ds)} 条，验证 {len(val_ds)} 条，测试 {len(test_ds)} 条；每个 epoch {len(train_dl)} 步")
for epoch in range(15):
    t0 = time.perf_counter()
    model.train()
    seen, correct, loss_sum = 0, 0, 0.0
    for x, y in train_dl:
        x, y = x.to(device), y.to(device)
        logits = model(x)                           # 1 前向
        loss = loss_fn(logits, y)                   # 2 损失
        opt.zero_grad()                             # 3 清零
        loss.backward()                             # 4 反向
        opt.step()                                  # 5 更新
        loss_sum += loss.item() * len(y)            # 记录用 .item()，不要累加张量
        correct += (logits.argmax(1) == y).sum().item()
        seen += len(y)
    vl, va = evaluate(val_dl)
    for k, v in zip(hist, (loss_sum / seen, correct / seen, vl, va)):
        hist[k].append(round(v, 4))
    print(f"epoch {epoch + 1:2d}  训练 损失 {loss_sum / seen:.3f} 准确率 {correct / seen:.3f}  |  验证 损失 {vl:.3f} 准确率 {va:.3f}  ({time.perf_counter() - t0:.1f} s)")

tl, ta = evaluate(test_dl)
print(f"测试集：损失 {tl:.3f}，准确率 {ta:.3f}")

# 混淆矩阵：行是真实类别，列是预测类别
cm = torch.zeros(10, 10, dtype=torch.long)
model.eval()
with torch.no_grad():
    for x, y in val_dl:
        pred = model(x.to(device)).argmax(1).cpu()
        cm += torch.bincount(y * 10 + pred, minlength=100).reshape(10, 10)
recall = cm.diag() / cm.sum(1)
precision = cm.diag() / cm.sum(0)
for i in range(10):
    print(f"  {CLASSES[i]:4s} 召回率 {recall[i]:.3f}  精确率 {precision[i]:.3f}")
worst = cm.clone(); worst.fill_diagonal_(0)
i, j = divmod(worst.argmax().item(), 10)
print(f"最常见的错误：把 {CLASSES[i]} 认成 {CLASSES[j]}，{worst[i, j].item()} 次")

if "--json" in sys.argv:
    print(json.dumps({"hist": hist, "cm": cm.tolist()}))
