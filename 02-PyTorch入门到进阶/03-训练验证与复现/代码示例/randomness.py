"""阶段 03 第 3 章：训练里的随机性从哪里来，怎样固定，固定之后还剩多少差异。"""
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torchvision import datasets

device = "cuda" if torch.cuda.is_available() else "cpu"


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)              # 同时设置 CPU 和所有 GPU 的种子


# 1) 初始化：不固定种子，每次都不一样；固定之后完全一样
print("1) 初始化")
print("   不固定种子，两次相同吗：", nn.Linear(3, 1).weight.data.flatten().tolist() == nn.Linear(3, 1).weight.data.flatten().tolist())
seed_everything(0); w1 = nn.Linear(3, 1).weight.data.clone()
seed_everything(0); w2 = nn.Linear(3, 1).weight.data.clone()
print("   固定种子 0，两次相同吗：", torch.equal(w1, w2), [round(v, 4) for v in w1.flatten().tolist()])

# 2) 浮点加法不满足结合律：同样的数，加的顺序不同，结果不同
print("2) 浮点加法的顺序")
print("   (0.1 + 0.2) + 0.3 =", (0.1 + 0.2) + 0.3, "   0.1 + (0.2 + 0.3) =", 0.1 + (0.2 + 0.3))

# 3) GPU 上用原子加法的算子：线程完成的先后不固定，加法顺序就不固定
if device == "cuda":
    x = torch.randn(1_000_000, device=device, generator=torch.Generator(device).manual_seed(0))
    idx = torch.randint(0, 10, (1_000_000,), device=device, generator=torch.Generator(device).manual_seed(1))
    runs = {torch.zeros(10, device=device).index_add_(0, idx, x)[0].item() for _ in range(20)}
    print(f"3) index_add_ 同样的输入算 20 次，得到 {len(runs)} 个不同的结果，例如",
          " ".join(f"{v:.4f}" for v in sorted(runs)[:3]))
    torch.use_deterministic_algorithms(True)
    runs = {torch.zeros(10, device=device).index_add_(0, idx, x)[0].item() for _ in range(20)}
    print(f"   打开 use_deterministic_algorithms 后：{len(runs)} 个结果", " ".join(f"{v:.4f}" for v in runs))
    torch.use_deterministic_algorithms(False)

# 4) 同一份代码、只换种子，结果差多少
ROOT = Path(__file__).resolve().parents[2] / "data"
ds = datasets.FashionMNIST(ROOT, train=True, download=True)
X = ds.data.float().div(255).sub(0.286).div(0.353).flatten(1).to(device)
Y = ds.targets.to(device)
perm = torch.randperm(len(X), generator=torch.Generator().manual_seed(0)).to(device)
val_idx, train_idx = perm[:5000], perm[5000:]        # 划分固定，不随种子变


def train(seed, lr, epochs=3, bs=128):
    seed_everything(seed)                             # 种子决定：初始化 + 打乱顺序 + Dropout
    model = nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Dropout(0.2),
                          nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 10)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        model.train()
        order = train_idx[torch.randperm(len(train_idx), device=device)]
        for k in range(0, len(order), bs):
            b = order[k:k + bs]
            loss = F.cross_entropy(model(X[b]), Y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        return (model(X[val_idx]).argmax(1) == Y[val_idx]).float().mean().item()


print("4) 同一种子跑两次：", f"{train(0, 1e-3):.4f}", f"{train(0, 1e-3):.4f}")
res = {}
for lr in [1e-3, 2e-3]:
    accs = [train(s, lr) for s in range(10)]
    res[lr] = accs
    t = torch.tensor(accs)
    print(f"   lr={lr:g}  10 个种子：{' '.join(f'{a:.4f}' for a in accs)}")
    print(f"            平均 {t.mean():.4f}  标准差 {t.std():.4f}  最低 {t.min():.4f}  最高 {t.max():.4f}")
wins = sum(a > b for a, b in zip(res[2e-3], res[1e-3]))
print(f"   同一个种子下，lr=2e-3 赢了 {wins} / 10 次")
