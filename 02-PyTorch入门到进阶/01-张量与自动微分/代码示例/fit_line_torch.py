"""第 1 章：同一个任务用 PyTorch 来做。梯度不再手推，由 autograd 自动计算。"""
import torch

x = torch.tensor([0.5, 1.0, 1.4, 2.0, 2.3, 2.9, 3.4, 4.0])
y = torch.tensor([8.9, 8.8, 11.8, 13.7, 15.0, 17.5, 18.7, 21.9])

w = torch.zeros((), requires_grad=True)   # 标量参数，要求记录梯度
b = torch.zeros((), requires_grad=True)
lr = 0.1

for step in range(101):
    pred = w * x + b                      # 一次算完 8 个样本：张量运算
    loss = ((pred - y) ** 2).mean()       # 均方误差
    if step % 20 == 0:
        print(f"step {step:3d}  w={w.item():6.3f}  b={b.item():6.3f}  loss={loss.item():8.3f}")
    loss.backward()                       # 自动求出 w.grad、b.grad
    with torch.no_grad():                 # 更新参数这一步不需要记录梯度
        w -= lr * w.grad
        b -= lr * b.grad
    w.grad = None                         # 清掉这一步的梯度，下一步重新算
    b.grad = None

print(f"学到的规律：运费 ≈ {b.item():.2f} + {w.item():.2f} × 重量")
