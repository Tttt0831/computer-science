"""第 2 章：步长、view 与 reshape、连续性。"""
import torch

x = torch.arange(12).reshape(3, 4)
print("x 形状", tuple(x.shape), "步长", x.stride(), "连续?", x.is_contiguous())

t = x.t()                                   # 转置：不复制数据，只交换步长
print("x.t() 形状", tuple(t.shape), "步长", t.stride(), "连续?", t.is_contiguous())
print("共享同一块存储?", t.data_ptr() == x.data_ptr())

# 元素 (i, j) 在存储中的位置 = i * stride[0] + j * stride[1]
i, j = 2, 1
print(f"t[{i},{j}] = {t[i, j].item()}，存储位置 = {i}*{t.stride(0)} + {j}*{t.stride(1)} = {i*t.stride(0) + j*t.stride(1)}")

try:
    t.view(12)
except RuntimeError as e:
    print("t.view(12) 报错:", str(e).split(".")[0])
r = t.reshape(12)                           # reshape 在必要时会复制
print("t.reshape(12):", r.tolist(), "复制了?", r.data_ptr() != x.data_ptr())
c = t.contiguous()
print("t.contiguous() 步长", c.stride(), "复制了?", c.data_ptr() != x.data_ptr())

# view 共享存储：改一个，另一个也变
v = x.view(2, 6)
v[0, 0] = 100
print("改 v[0,0] 后 x[0,0] =", x[0, 0].item())

# 增减维度
y = torch.zeros(3, 4)
print("unsqueeze(0):", tuple(y.unsqueeze(0).shape), "| unsqueeze(-1):", tuple(y.unsqueeze(-1).shape))
img = torch.zeros(224, 224, 3)              # 高、宽、通道（图片文件常见的排法）
print("permute(2,0,1):", tuple(img.permute(2, 0, 1).shape), "（PyTorch 习惯通道在前）")
