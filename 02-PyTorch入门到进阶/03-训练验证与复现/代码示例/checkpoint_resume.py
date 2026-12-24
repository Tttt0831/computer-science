"""阶段 03 第 3 章：检查点里该存什么，以及中断后怎样无缝恢复。
三种跑法，都是 6 个 epoch，第 3 个 epoch 结束时“中断”：
  A 一口气跑完；
  B 保存完整检查点（模型 + 优化器 + 调度器 + epoch + 随机数状态），恢复后接着跑；
  C 只保存了模型权重，恢复时优化器、调度器从头开始。"""
import io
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
X = ds.data.float().div(255).sub(0.286).div(0.353).flatten(1).to(device)
Y = ds.targets.to(device)
perm = torch.randperm(len(X), generator=torch.Generator().manual_seed(0)).to(device)
val_idx, train_idx = perm[:5000], perm[5000:]
EPOCHS, BS, LOG_EVERY = 6, 128, 43                    # 每 epoch 430 步，每 43 步记一次平均损失


def build():
    model = nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Dropout(0.2),
                          nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 10)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    return model, opt, sched


def run_epochs(model, opt, sched, start, stop, log):
    for epoch in range(start, stop):
        model.train()
        order = train_idx[torch.randperm(len(train_idx), device=device)]
        acc = 0.0
        for step, k in enumerate(range(0, len(order), BS), 1):
            b = order[k:k + BS]
            loss = F.cross_entropy(model(X[b]), Y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            acc += loss.item()
            if step % LOG_EVERY == 0:
                log.append(round(acc / LOG_EVERY, 4))
                acc = 0.0
        sched.step()


def val_loss(model):
    model.eval()
    with torch.no_grad():
        return F.cross_entropy(model(X[val_idx]), Y[val_idx]).item()


def size_of(obj):
    buf = io.BytesIO()
    torch.save(obj, buf)
    return buf.getbuffer().nbytes


# A：一口气跑完
torch.manual_seed(0)
mA, oA, sA = build()
logA = []
run_epochs(mA, oA, sA, 0, EPOCHS, logA)

# 前 3 个 epoch（B、C 共用）
torch.manual_seed(0)
m, o, s = build()
log_before = []
run_epochs(m, o, s, 0, 3, log_before)
ckpt = {
    "epoch": 3,
    "model": m.state_dict(),
    "optimizer": o.state_dict(),
    "scheduler": s.state_dict(),
    "rng_cpu": torch.get_rng_state(),
    "rng_cuda": torch.cuda.get_rng_state_all() if device == "cuda" else None,
}
buf = io.BytesIO()
torch.save(ckpt, buf)                                  # 真实代码里：torch.save(ckpt, "ckpt.pt")
weights_only = io.BytesIO()
torch.save(m.state_dict(), weights_only)
del m, o, s                                            # 模拟进程崩溃：内存里的东西全没了

# B：完整恢复
torch.manual_seed(1234)                                # 新进程的随机状态和原来不同
mB, oB, sB = build()
buf.seek(0)
c = torch.load(buf)                                    # 默认 weights_only=True：只允许张量和基本类型
mB.load_state_dict(c["model"])
oB.load_state_dict(c["optimizer"])
sB.load_state_dict(c["scheduler"])
torch.set_rng_state(c["rng_cpu"])
if c["rng_cuda"] is not None:
    torch.cuda.set_rng_state_all(c["rng_cuda"])
logB = list(log_before)
run_epochs(mB, oB, sB, c["epoch"], EPOCHS, logB)

# C：只恢复了模型权重
torch.manual_seed(1234)
mC, oC, sC = build()
weights_only.seek(0)
mC.load_state_dict(torch.load(weights_only))
logC = list(log_before)
run_epochs(mC, oC, sC, 3, EPOCHS, logC)               # 优化器的动量清零了，学习率回到 1e-3

same = all(torch.equal(a, b) for a, b in zip(mA.state_dict().values(), mB.state_dict().values()))
print(f"A 一口气跑完：      验证损失 {val_loss(mA):.4f}")
print(f"B 完整检查点恢复：  验证损失 {val_loss(mB):.4f}   参数与 A 完全相同：{same}")
print(f"C 只恢复模型权重：  验证损失 {val_loss(mC):.4f}")
print(f"恢复后第 1 段（43 步）平均训练损失：A {logA[30]:.4f}  B {logB[30]:.4f}  C {logC[30]:.4f}")
print(f"中断前最后一段：{log_before[-1]:.4f}")

n_params = sum(p.numel() for p in mA.parameters())
print(f"\n参数个数 {n_params:,}（float32 共 {n_params * 4 / 1024:.1f} KB）")
for k in ["model", "optimizer", "scheduler", "rng_cpu", "rng_cuda", "epoch"]:
    print(f"  {k:10s} {size_of(ckpt[k]) / 1024:8.1f} KB")
print(f"  完整检查点  {buf.getbuffer().nbytes / 1024:7.1f} KB；只存权重 {weights_only.getbuffer().nbytes / 1024:.1f} KB")
print("优化器状态里每个参数存了：", sorted(c["optimizer"]["state"][0].keys()))
print("调度器状态：", {k: (round(v, 6) if isinstance(v, float) else v) for k, v in c["scheduler"].items() if k in ("last_epoch", "_last_lr")})

if "--json" in sys.argv:
    print(json.dumps({"A": logA, "B": logB, "C": logC}))
