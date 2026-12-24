"""阶段 04 第 1 章：卷积的基本运算。
1) 手写二维卷积，和 F.conv2d 对比；
2) 输出尺寸公式；
3) 全连接层和卷积层的参数量对比。"""
import torch
import torch.nn.functional as F
from torch import nn

# 1) 手写卷积（严格说是互相关：核不翻转，深度学习框架都这样做）
x = torch.tensor([[1., 2, 0, 1, 3],
                  [0, 1, 3, 2, 1],
                  [2, 0, 1, 0, 2],
                  [1, 3, 2, 1, 0],
                  [0, 1, 0, 2, 1]])
k = torch.tensor([[1., 0, -1],
                  [1, 0, -1],
                  [1, 0, -1]])                       # 竖直边缘检测核：左边亮、右边暗时输出为正


def conv2d_loops(x, k):
    H, W = x.shape
    kh, kw = k.shape
    out = torch.zeros(H - kh + 1, W - kw + 1)
    for i in range(out.shape[0]):
        for j in range(out.shape[1]):
            out[i, j] = (x[i:i + kh, j:j + kw] * k).sum()   # 窗口与核逐元素相乘再求和
    return out


mine = conv2d_loops(x, k)
ref = F.conv2d(x[None, None], k[None, None])[0, 0]   # conv2d 要求 (N, C, H, W) 形状
print("手写结果：\n", mine)
print("F.conv2d 结果相同：", torch.equal(mine, ref))
terms = [f"{a:g}×{b:g}" if b >= 0 else f"{a:g}×({b:g})" for a, b in zip(x[:3, :3].flatten().tolist(), k.flatten().tolist())]
print("左上角 =", " + ".join(terms), "=", mine[0, 0].item())

# 2) 输出尺寸：⌊(n + 2p − k) / s⌋ + 1
print("\n输入 28×28，不同的核大小 k、填充 p、步长 s：")
for kk, p, s in [(3, 0, 1), (3, 1, 1), (5, 2, 1), (3, 1, 2), (7, 3, 2), (2, 0, 2)]:
    y = nn.Conv2d(1, 1, kk, stride=s, padding=p)(torch.zeros(1, 1, 28, 28))
    print(f"  k={kk} p={p} s={s}: 公式 {(28 + 2 * p - kk) // s + 1:2d}，实际 {tuple(y.shape[-2:])}")

# 3) 参数量
fc = nn.Linear(28 * 28, 28 * 28)                      # 输入输出都是 784 个数
conv = nn.Conv2d(1, 1, 3, padding=1)                  # 输入输出也都是 1×28×28
conv32 = nn.Conv2d(3, 32, 3, padding=1)
count = lambda m: sum(p.numel() for p in m.parameters())
print(f"\n全连接 784→784：{count(fc):,} 个参数")
print(f"卷积 1→1 通道，3×3：{count(conv)} 个参数（9 个权重 + 1 个偏置）")
print(f"卷积 3→32 通道，3×3：{count(conv32):,} 个参数 = 32 × (3 × 3 × 3) + 32，权重形状 {tuple(conv32.weight.shape)}")
