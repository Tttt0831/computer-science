"""阶段 03 第 3 章：迁移学习。
拿一个在 ImageNet（128 万张自然照片、1000 类）上训练好的 ResNet-18，
用到 FashionMNIST 上，而且每类只给很少的标注数据。比较三种做法：
  从头训练：同样的 ResNet-18 结构，随机初始化；
  冻结特征：预训练部分一动不动，只训练新的输出层（也叫线性探测）；
  全部微调：所有参数都训练，预训练部分用小 10 倍的学习率。
第一次运行会下载约 45 MB 的预训练权重。"""
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torchvision import datasets
from torchvision.models import resnet18, ResNet18_Weights

ROOT = Path(__file__).resolve().parents[2] / "data"
device = "cuda" if torch.cuda.is_available() else "cpu"
ds = datasets.FashionMNIST(ROOT, train=True, download=True)
X = ds.data.float().div(255).unsqueeze(1)               # (60000, 1, 28, 28)，先放在 CPU
Y = ds.targets
perm = torch.randperm(len(X), generator=torch.Generator().manual_seed(0))
val_idx, pool = perm[:5000], perm[5000:]
MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)


def prep(idx):
    """预训练模型见过的是 3 通道彩色照片：放大到 64×64、复制成 3 通道、按 ImageNet 的均值方差归一化。"""
    x = X[idx].to(device)
    x = F.interpolate(x, size=64, mode="bilinear", align_corners=False).repeat(1, 3, 1, 1)
    return (x - MEAN) / STD


def make(method):
    weights = None if method == "从头训练" else ResNet18_Weights.DEFAULT
    model = resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, 10)      # 换掉原来 1000 类的输出层
    model = model.to(device)
    if method == "冻结特征":
        for name, p in model.named_parameters():
            p.requires_grad = name.startswith("fc.")
        return model, [{"params": model.fc.parameters(), "lr": 1e-3}]
    if method == "全部微调":
        body = [p for n, p in model.named_parameters() if not n.startswith("fc.")]
        return model, [{"params": body, "lr": 1e-4}, {"params": model.fc.parameters(), "lr": 1e-3}]
    return model, [{"params": model.parameters(), "lr": 1e-3}]


@torch.no_grad()
def accuracy(model):
    model.eval()
    correct = sum((model(prep(val_idx[k:k + 500])).argmax(1).cpu() == Y[val_idx[k:k + 500]]).sum().item()
                  for k in range(0, len(val_idx), 500))
    return correct / len(val_idx)


def run(method, idx, seed, steps=300, bs=64):
    torch.manual_seed(seed)
    model, groups = make(method)
    opt = torch.optim.Adam(groups)
    for _ in range(steps):
        model.train()
        if method == "冻结特征":
            model.eval()                                  # 冻结的部分连 BN 的统计量也不更新
        b = idx[torch.randint(0, len(idx), (min(bs, len(idx)),))]
        loss = F.cross_entropy(model(prep(b)), Y[b].to(device))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return accuracy(model)


METHODS = ["从头训练", "冻结特征", "全部微调"]
for m in METHODS:
    model, _ = make(m)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"{m}：可训练参数 {n_train:>10,} / {sum(p.numel() for p in model.parameters()):,}")

print("\n每类样本数    " + "    ".join(METHODS) + "    （2 个种子平均的验证准确率）")
t0 = time.time()
for n in [5, 20, 100, 500]:
    g = torch.Generator().manual_seed(n)
    idx = torch.cat([pool[Y[pool] == c][torch.randperm(int((Y[pool] == c).sum()), generator=g)[:n]] for c in range(10)])
    row = [sum(run(m, idx, s) for s in range(2)) / 2 for m in METHODS]
    print(f"{n:6d}（共 {len(idx):4d} 张）" + "".join(f"{a:11.3f}" for a in row))
print(f"\n总用时 {time.time() - t0:.0f} 秒")
