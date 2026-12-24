"""第 1 章：不用任何框架，用梯度下降从 8 条快递记录里学出“运费 = b + w × 重量”。"""

# 训练数据：重量（kg）和运费（元）
xs = [0.5, 1.0, 1.4, 2.0, 2.3, 2.9, 3.4, 4.0]
ys = [8.9, 8.8, 11.8, 13.7, 15.0, 17.5, 18.7, 21.9]
n = len(xs)


def predict(w, b, x):
    """模型：一条直线。"""
    return w * x + b


def loss(w, b):
    """损失：均方误差。"""
    return sum((predict(w, b, x) - y) ** 2 for x, y in zip(xs, ys)) / n


def grad(w, b):
    """梯度：损失对 w、b 的偏导数（手推公式）。"""
    gw = sum(2 * (predict(w, b, x) - y) * x for x, y in zip(xs, ys)) / n
    gb = sum(2 * (predict(w, b, x) - y) for x, y in zip(xs, ys)) / n
    return gw, gb


w, b = 0.0, 0.0      # 参数从 0 开始
lr = 0.1             # 学习率
for step in range(101):
    if step % 20 == 0:
        print(f"step {step:3d}  w={w:6.3f}  b={b:6.3f}  loss={loss(w, b):8.3f}")
    gw, gb = grad(w, b)
    w -= lr * gw     # 沿梯度的反方向走一小步
    b -= lr * gb

print(f"学到的规律：运费 ≈ {b:.2f} + {w:.2f} × 重量")
print(f"预测 2.5 kg 的运费：{predict(w, b, 2.5):.2f} 元")

# 用数值方法检查手推的梯度公式
h = 1e-5
num_gw = (loss(w + h, b) - loss(w - h, b)) / (2 * h)
print(f"梯度检查：公式 {grad(w, b)[0]:.6f}  数值 {num_gw:.6f}")
