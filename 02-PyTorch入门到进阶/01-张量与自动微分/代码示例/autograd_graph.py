"""第 3 章：看 autograd 记下的计算图，并核对反向传播算出的梯度。"""
import torch

x = torch.tensor([1.0, 2.0])               # 两个样本的输入（数据，不需要梯度）
y = torch.tensor([8.8, 13.7])              # 两个样本的标签
w = torch.tensor(2.0, requires_grad=True)  # 参数：需要梯度
b = torch.tensor(1.0, requires_grad=True)

# 前向：每一步都单独起名，方便观察
u = w * x          # (2,)
z = u + b          # (2,)
r = z - y          # (2,) 残差
s = r ** 2         # (2,) 平方误差
L = s.mean()       # ()   损失

for name, t in [("u", u), ("z", z), ("r", r), ("s", s), ("L", L)]:
    print(f"{name} = {[round(v, 3) for v in t.reshape(-1).tolist()]}  grad_fn = {type(t.grad_fn).__name__}")
print("w 是叶子?", w.is_leaf, "| u 是叶子?", u.is_leaf, "| x 需要梯度?", x.requires_grad)
# 从 L 沿 grad_fn 往回走，看到的就是反向传播要经过的路线
fn, chain = L.grad_fn, []
while fn is not None:
    chain.append(type(fn).__name__)
    nxt = [f for f, _ in fn.next_functions if f is not None]
    fn = nxt[0] if nxt else None
print("反向路线:", " -> ".join(chain[:3]), "->")
print("        ", " -> ".join(chain[3:]))
print("MulBackward0 的输入:", [type(f).__name__ if f else None for f, _ in u.grad_fn.next_functions])

r.retain_grad()    # 中间结果默认不保存 .grad，想看就要先声明
L.backward()
print("dL/dr =", [round(v, 3) for v in r.grad.tolist()])
print("dL/dw =", round(w.grad.item(), 3), " dL/db =", round(b.grad.item(), 3))

# 手推核对：dL/dr = 2r/N，dL/dw = Σ dL/dr · x，dL/db = Σ dL/dr
with torch.no_grad():
    g = 2 * (w * x + b - y) / 2
    print("手推  dL/dw =", round((g * x).sum().item(), 3), " dL/db =", round(g.sum().item(), 3))

# 一个变量被用了两次：梯度沿两条路径相加
a = torch.tensor(3.0, requires_grad=True)
f = a * a + a      # df/da = 2a + 1 = 7
f.backward()
print("f = a*a + a 在 a=3 处 df/da =", a.grad.item())
