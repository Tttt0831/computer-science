"""阶段 02 第 1 章：nn.Linear 与 nn.Module 的基本用法。"""
import torch
from torch import nn

torch.manual_seed(0)

# 1) nn.Linear 就是 y = x @ W.T + b
layer = nn.Linear(3, 2)                       # 输入 3 维，输出 2 维
print("weight 形状:", tuple(layer.weight.shape), "| bias 形状:", tuple(layer.bias.shape))
x = torch.randn(4, 3)                         # 一批 4 个样本
y1 = layer(x)
y2 = x @ layer.weight.T + layer.bias
print("输出形状:", tuple(y1.shape), "| 与手写公式一致?", torch.allclose(y1, y2))
print("参数需要梯度?", layer.weight.requires_grad)


# 2) 自定义模块：在 __init__ 里创建子模块，在 forward 里写计算
class MLP(nn.Module):
    def __init__(self, d_in, d_hidden, d_out):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(d_hidden, d_out)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


model = MLP(2, 16, 1)
for name, p in model.named_parameters():
    print(f"  {name:12s} {str(tuple(p.shape)):10s} {p.numel():4d} 个")
print("参数总数:", sum(p.numel() for p in model.parameters()))
print("输出形状:", tuple(model(torch.randn(8, 2)).shape))

# 3) 同样的结构用 Sequential 写
seq = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 1))
print(seq)
print("Sequential 参数总数:", sum(p.numel() for p in seq.parameters()))

# 4) 普通张量属性不会被注册成参数
class Bad(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.randn(3, requires_grad=True)       # 普通张量：不会被登记
        self.v = nn.Parameter(torch.randn(3))              # 参数：会被登记
print("Bad 里登记的参数:", [n for n, _ in Bad().named_parameters()])
