"""第 3 章：梯度累加、no_grad 与 detach 的效果。"""
import torch

x = torch.tensor([0.5, 1.0, 1.4, 2.0, 2.3, 2.9, 3.4, 4.0])
y = torch.tensor([8.9, 8.8, 11.8, 13.7, 15.0, 17.5, 18.7, 21.9])

# 1) 不清零，梯度会累加
w = torch.zeros((), requires_grad=True)
for i in range(3):
    loss = ((w * x - y) ** 2).mean()
    loss.backward()
    print(f"第 {i + 1} 次 backward 后 w.grad = {w.grad.item():.2f}")   # w 没变，每次加同样的梯度

# 2) 第 1 章的训练循环，对比“每步清零”和“忘了清零”
def train(zero_grad, lr=0.01, steps=100):
    w = torch.zeros((), requires_grad=True)
    b = torch.zeros((), requires_grad=True)
    hist = []
    for step in range(steps + 1):
        loss = ((w * x + b - y) ** 2).mean()
        hist.append(loss.item())
        loss.backward()
        with torch.no_grad():
            w -= lr * w.grad
            b -= lr * b.grad
        if zero_grad:
            w.grad = None
            b.grad = None
    return hist

ok, bad = train(True), train(False)
for s in (0, 5, 10, 20, 50, 100):
    print(f"step {s:3d}  清零 loss={ok[s]:10.3f}   忘了清零 loss={bad[s]:10.3f}")

# 3) no_grad：里面的运算不记录计算图
w = torch.tensor(2.0, requires_grad=True)
with torch.no_grad():
    p = w * x
print("no_grad 里算出的 p.requires_grad =", p.requires_grad, "| grad_fn =", p.grad_fn)

# 4) detach：从图上“剪断”，梯度不会穿过它
w = torch.tensor(2.0, requires_grad=True)
h = w * 3
out = h * h.detach()          # 第二个 h 被当作常数 6
out.backward()
print("out = h * h.detach()，dout/dw =", w.grad.item(), "（不剪断应为 2·h·3 = 36）")
