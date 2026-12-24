"""阶段 02 第 2 章：在一个“狭长山谷”上比较 SGD、动量和 Adam。
f(x, y) = 0.5·x² + 25·y²：沿 y 方向陡（曲率 50），沿 x 方向缓（曲率 1）。"""
import torch


def f(p):
    return 0.5 * p[0] ** 2 + 25 * p[1] ** 2


def run(make_opt, steps=500, start=(-4.5, 1.0)):
    p = torch.tensor(start, requires_grad=True)
    opt = make_opt([p])
    for k in range(steps):
        loss = f(p)
        if loss.item() < 1e-3:
            return k
        opt.zero_grad()
        loss.backward()
        opt.step()                      # 优化器根据 p.grad 更新 p
    return None


configs = [
    ("SGD        lr=0.035", lambda P: torch.optim.SGD(P, lr=0.035)),
    ("SGD        lr=0.041", lambda P: torch.optim.SGD(P, lr=0.041)),
    ("动量 0.8   lr=0.02 ", lambda P: torch.optim.SGD(P, lr=0.02, momentum=0.8)),
    ("动量 0.9   lr=0.02 ", lambda P: torch.optim.SGD(P, lr=0.02, momentum=0.9)),
    ("Adam       lr=0.3  ", lambda P: torch.optim.Adam(P, lr=0.3)),
]
for name, make in configs:
    k = run(make)
    print(f"{name}  " + (f"损失降到 0.001 以下用了 {k} 步" if k is not None else "没有收敛：沿 y 方向发散"))

# 第一步各走了多远：SGD 正比于梯度，Adam 每个坐标都走 lr
for name, make in [("SGD  lr=0.035", configs[0][1]), ("Adam lr=0.3  ", configs[4][1])]:
    p = torch.tensor([-4.5, 1.0], requires_grad=True)
    opt = make([p])
    f(p).backward()
    g = p.grad.clone()
    opt.step()
    d = (p.detach() - torch.tensor([-4.5, 1.0])).tolist()
    print(f"{name} 梯度 = ({g[0]:.1f}, {g[1]:.1f})  第一步位移 = ({d[0]:+.4f}, {d[1]:+.4f})")
