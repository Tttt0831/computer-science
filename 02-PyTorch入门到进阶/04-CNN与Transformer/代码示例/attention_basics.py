"""阶段 04 第 2 章：注意力的每一步。
1) 一个查询、四个键值对：打分、缩放、softmax、加权求和，和 F.scaled_dot_product_attention 对比；
2) 为什么要除以 √d；
3) 因果掩码与填充掩码；
4) 多头注意力：手写实现和 nn.MultiheadAttention 对比。"""
import json
import math
import sys

import torch
import torch.nn.functional as F
from torch import nn

torch.set_printoptions(precision=3, sci_mode=False)

# 1) 软查字典
K = torch.tensor([[1., 0], [0, 1], [1, 1], [-1, 0]])        # 4 个键
V = torch.tensor([[10., 0], [0, 10], [5, 5], [-10, 0]])     # 4 个值
q = torch.tensor([2., 0.5])                                 # 1 个查询
scores = K @ q                                              # 查询与每个键的点积
scaled = scores / math.sqrt(2)                              # 除以 √d，d = 2
w = scaled.softmax(-1)
out = w @ V
print("1) 打分 q·k：", scores.tolist())
print("   除以 √2：", [round(v, 3) for v in scaled.tolist()])
print("   softmax 权重：", [round(v, 3) for v in w.tolist()], " 和 =", round(w.sum().item(), 3))
print("   输出 = Σ 权重 × 值：", [round(v, 3) for v in out.tolist()])
ref = F.scaled_dot_product_attention(q[None, None], K[None], V[None])[0, 0]
print("   与 F.scaled_dot_product_attention 相同：", torch.allclose(out, ref))

# 2) 点积的尺度随维度增长
print("\n2) 随机向量（每个分量 ~ N(0, 1)），16 个键：")
g = torch.Generator().manual_seed(0)
for d in [4, 16, 64, 256, 1024]:
    qs = torch.randn(2000, 1, d, generator=g)
    ks = torch.randn(2000, 16, d, generator=g)
    s = (qs * ks).sum(-1)                                   # (2000, 16) 个点积
    raw = s.softmax(-1).max(-1).values.mean().item()
    sc = (s / math.sqrt(d)).softmax(-1).max(-1).values.mean().item()
    print(f"   d={d:5d}：点积标准差 {s.std().item():6.2f}（√d = {math.sqrt(d):5.2f}）  "
          f"最大权重平均 不缩放 {raw:.3f}  缩放后 {sc:.3f}")

# 3) 掩码：5 个词元的自注意力
torch.manual_seed(0)
T, d = 5, 4
X = torch.randn(T, d)
Wq, Wk = torch.randn(d, d) * 0.5, torch.randn(d, d) * 0.5
S = (X @ Wq) @ (X @ Wk).T / math.sqrt(d)                   # (5, 5) 打分矩阵
causal = torch.ones(T, T).tril().bool()                    # 下三角：只能看自己和之前
pad = torch.tensor([True, True, True, False, False])       # 最后两个是填充
print("\n3) 打分矩阵：\n", S)
print("   因果掩码后的权重：\n", S.masked_fill(~causal, float("-inf")).softmax(-1))
print("   填充掩码后的权重（每行最后两列为 0）：\n", S.masked_fill(~pad, float("-inf")).softmax(-1))

# PyTorch 里的两种写法，注意布尔掩码的含义正好相反
Q, Kx, Vx = X @ Wq, X @ Wk, X
mine = S.masked_fill(~causal, float("-inf")).softmax(-1) @ Vx
a = F.scaled_dot_product_attention(Q[None], Kx[None], Vx[None], attn_mask=causal)[0]   # True = 参与注意力
b = F.scaled_dot_product_attention(Q[None], Kx[None], Vx[None], is_causal=True)[0]
print("   SDPA attn_mask（True 表示保留）与手写相同：", torch.allclose(mine, a, atol=1e-6))
print("   SDPA is_causal=True 与手写相同：", torch.allclose(mine, b, atol=1e-6))
m1 = nn.MultiheadAttention(d, 1, batch_first=True)
x1 = X[None]
keep, _ = m1(x1, x1, x1, key_padding_mask=~pad[None])      # True = 忽略这个位置
wrong, _ = m1(x1, x1, x1, key_padding_mask=pad[None])
ref1, _ = m1(x1[:, :3], x1[:, :3], x1[:, :3])              # 干脆只给前 3 个词元
print("   nn.MultiheadAttention 的 key_padding_mask 用 True 表示“忽略”：",
      torch.allclose(keep[:, :3], ref1, atol=1e-6), "；传反了：", torch.allclose(wrong[:, :3], ref1, atol=1e-6))

# 打乱顺序：注意力本身不知道词元的先后
perm = torch.tensor([3, 0, 4, 1, 2])
att = lambda Z: ((Z @ Wq) @ (Z @ Wk).T / math.sqrt(d)).softmax(-1) @ Z
print("   打乱输入顺序，输出只是跟着打乱：", torch.allclose(att(X[perm]), att(X)[perm], atol=1e-6))

# 4) 多头注意力
torch.manual_seed(0)
E, H = 8, 2
mha = nn.MultiheadAttention(E, H, batch_first=True)
x = torch.randn(1, T, E)
ref, _ = mha(x, x, x)
Wqkv, bqkv = mha.in_proj_weight, mha.in_proj_bias          # 三个投影拼在一起：(3E, E)
qkv = x @ Wqkv.T + bqkv                                    # (1, T, 3E)
q_, k_, v_ = qkv.chunk(3, dim=-1)                          # 各 (1, T, E)
split = lambda t: t.view(1, T, H, E // H).transpose(1, 2)  # → (1, H, T, E/H)：每个头一份
o = F.scaled_dot_product_attention(split(q_), split(k_), split(v_))   # (1, H, T, E/H)
o = o.transpose(1, 2).reshape(1, T, E)                     # 拼回 (1, T, E)
mine = mha.out_proj(o)
n = sum(p.numel() for p in mha.parameters())
print(f"\n4) 手写多头与 nn.MultiheadAttention 相同：{torch.allclose(mine, ref, atol=1e-6)}")
print(f"   E={E}, H={H}：参数 {n} = 4 × {E}² + 4 × {E}；每个头的维度 {E // H}")
print("   形状：", tuple(x.shape), "→ 拆成多头", tuple(split(q_).shape), "→ 拼回", tuple(o.shape))

# 5) 分块计算 softmax 加权和：一次只看两个打分，不需要整行打分同时在内存里
s5 = torch.tensor([1.0, 3.0, 0.5, 2.0, 4.0, 1.5, 0.0, 2.5])
v5 = torch.tensor([1., 2, 3, 4, 5, 6, 7, 8])
full = (s5.softmax(-1) * v5).sum().item()
m, l, acc = float("-inf"), 0.0, 0.0
print("\n5) 在线 softmax，每块 2 个打分：")
for i in range(0, 8, 2):
    sb, vb = s5[i:i + 2], v5[i:i + 2]
    m_new = max(m, sb.max().item())
    fix = math.exp(m - m_new)                              # 旧的累计值要按新的最大值重新换算
    e = (sb - m_new).exp()
    l = l * fix + e.sum().item()
    acc = acc * fix + (e * vb).sum().item()
    m = m_new
    print(f"   块 {i // 2 + 1} 打分 {sb.tolist()}：m = {m:.1f}  修正系数 {fix:.4f}  l = {l:.4f}  acc = {acc:.4f}")
print(f"   分块结果 acc / l = {acc / l:.4f}；一次算完整行 = {full:.4f}")

if "--json" in sys.argv:
    print(json.dumps({"S": [[round(v, 4) for v in r] for r in S.tolist()]}))
