"""阶段 02 第 2 章：三种常见的学习率调度，100 个 epoch，初始学习率 0.1。"""
import json
import math
import sys
import torch


def trace(make_sched, epochs=100):
    p = torch.zeros(1, requires_grad=True)
    opt = torch.optim.SGD([p], lr=0.1)
    sched = make_sched(opt)
    lrs = []
    for epoch in range(epochs):
        lrs.append(opt.param_groups[0]["lr"])
        # ……这里是一个 epoch 的训练：前向、反向、opt.step()……
        opt.step()
        sched.step()                     # 每个 epoch 结束调用一次
    return lrs


warm = 5
res = {
    "StepLR": trace(lambda o: torch.optim.lr_scheduler.StepLR(o, step_size=30, gamma=0.1)),
    "余弦退火": trace(lambda o: torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=100)),
    "预热 + 余弦": trace(lambda o: torch.optim.lr_scheduler.LambdaLR(
        o, lambda e: (e + 1) / warm if e < warm else 0.5 * (1 + math.cos(math.pi * (e - warm) / (100 - warm))))),
}
for name, lrs in res.items():
    print(f"{name:6s} epoch 0: {lrs[0]:.4f}  epoch 4: {lrs[4]:.4f}  epoch 30: {lrs[30]:.4f}  epoch 60: {lrs[60]:.4f}  epoch 99: {lrs[99]:.5f}")
if "--json" in sys.argv:
    print(json.dumps({k: [round(v, 5) for v in s] for k, s in res.items()}, ensure_ascii=False))
