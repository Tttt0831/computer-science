"""阶段 02 第 3 章：用 torchvision.transforms.v2 组合预处理与数据增强。"""
import torch
from torchvision.transforms import v2

torch.manual_seed(0)
img = torch.randint(0, 256, (3, 32, 32), dtype=torch.uint8)   # 一张 32×32 的 RGB 图（uint8，0–255）

train_tf = v2.Compose([
    v2.RandomCrop(32, padding=4),           # 四周补 4 像素后随机裁回 32×32：相当于随机平移
    v2.RandomHorizontalFlip(p=0.5),         # 一半概率左右翻转
    v2.ToDtype(torch.float32, scale=True),  # uint8 0–255 → float 0–1
    v2.Normalize(mean=[0.5] * 3, std=[0.25] * 3),
])
test_tf = v2.Compose([                      # 验证/测试：只做确定性的预处理，不做随机增强
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=[0.5] * 3, std=[0.25] * 3),
])

a, b = train_tf(img), train_tf(img)
print("原图:", img.dtype, tuple(img.shape), "取值", img.min().item(), "~", img.max().item())
print("变换后:", a.dtype, tuple(a.shape), "取值 %.2f ~ %.2f" % (a.min(), a.max()))
print("同一张图做两次训练变换，结果相同?", torch.equal(a, b))
print("测试变换两次，结果相同?", torch.equal(test_tf(img), test_tf(img)))

# 归一化：减均值、除标准差。均值和标准差必须只用训练集来算
data = torch.rand(1000, 3) * torch.tensor([255.0, 10.0, 1.0])  # 三个特征，尺度相差悬殊
mean, std = data.mean(0), data.std(0)
z = (data - mean) / std
print("归一化前各列标准差:", [round(v, 2) for v in std.tolist()])
print("归一化后各列均值:", [round(abs(v), 3) for v in z.mean(0).tolist()], "标准差:", [round(v, 3) for v in z.std(0).tolist()])
