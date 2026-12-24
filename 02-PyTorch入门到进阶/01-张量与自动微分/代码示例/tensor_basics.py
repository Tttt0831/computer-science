"""第 2 章：创建张量、数据类型、索引与广播。"""
import torch

# 形状与维度
img_batch = torch.zeros(32, 3, 224, 224)          # 32 张 RGB 图片
print("图片批:", img_batch.shape, "维数:", img_batch.ndim, "元素数:", img_batch.numel())

# 创建与数据类型
a = torch.tensor([1, 2, 3])
b = torch.tensor([1.0, 2.0, 3.0])
print("整数默认", a.dtype, "| 小数默认", b.dtype)
print("int64 + float32 ->", (a + b).dtype)          # 类型提升
print("每个元素字节数:", {str(t): torch.empty(0, dtype=t).element_size()
                          for t in [torch.float32, torch.float16, torch.bfloat16, torch.int64, torch.bool]})

# 索引与切片
x = torch.arange(24).reshape(4, 6)
print(x)
print("x[1]      ", x[1].tolist())
print("x[:, 2]   ", x[:, 2].tolist())
print("x[1:3, ::2]", x[1:3, ::2].tolist())
print("x[x % 5 == 0]", x[x % 5 == 0].tolist())
print("x[[0, 3]] 形状", tuple(x[[0, 3]].shape))

# 广播：从最右边的维度开始对齐，长度相等或有一边是 1 就能运算
row = torch.tensor([10, 20, 30, 40, 50, 60])         # 形状 (6,)
col = torch.tensor([[100], [200], [300], [400]])     # 形状 (4, 1)
print("(4,6) + (6,)  ->", tuple((x + row).shape))
print("(4,1) + (6,)  ->", tuple((col + row).shape))
try:
    x + torch.ones(4)
except RuntimeError as e:
    print("(4,6) + (4,)  -> 报错:", str(e).split("\n")[0])

# 矩阵乘法与归约
A = torch.ones(2, 3)
B = torch.arange(12.).reshape(3, 4)
print("(2,3) @ (3,4) ->", tuple((A @ B).shape), (A @ B)[0].tolist())
print("按列求和 sum(dim=0):", x.sum(dim=0).tolist())
print("按行求和 sum(dim=1, keepdim=True) 形状:", tuple(x.sum(dim=1, keepdim=True).shape))
