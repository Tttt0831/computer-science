"""阶段 06 第 2 章：量化的基本功，全部在阶段 04 小 GPT 的真实权重和激活值上做。
1) 手算：把 8 个权重量化成 4 位整数，再还原回来；
2) 位数：同一个权重矩阵量化成 8、6、4、3、2 位，误差怎样变化；
3) 粒度：整个矩阵共用一个缩放系数，还是每行一个、每 32 个一个；
4) 离群值：一个特别大的数会拖累整个矩阵；
5) 非对称：GELU 之后的激活值几乎都是正数，对称量化浪费了一半的整数。
python quant_basics.py                   # 打印结果
python quant_basics.py --json data.json  # 同时把网页可视化用的数据存进文件"""
import json
import math
import sys

import torch

from common import dev, get_gpt, quant_asym, quant_sym

model, chars, stoi, val = get_gpt()
W = model.blocks[0].mlp[0].weight.detach().float().cpu()          # 768 × 192
out = {}


rel = lambda a, b: ((a - b).norm() / b.norm()).item()             # 相对误差 ‖Ŵ − W‖ / ‖W‖
sqnr = lambda a, b: 20 * math.log10(1 / rel(a, b))                # 信号与量化噪声之比，dB

# ---------- 1) 手算 ----------
x = W[0, :8]
s = x.abs().max() / 7
q = torch.round(x / s)
xh = q * s + 0.0                                                     # + 0.0 把 -0.0 变成 0.0
print("1) 第 0 块 MLP 第一层权重的前 8 个数，量化成 4 位（-7 ~ 7）：")
print(f"   缩放系数 s = max|x| / 7 = {x.abs().max():.4f} / 7 = {s:.5f}")
print("      x          x / s     q     q × s      误差")
rows = []
for a, b, c, d in zip(x.tolist(), (x / s).tolist(), q.tolist(), xh.tolist()):
    rows.append([round(a, 4), round(b, 2), int(c), round(d, 4), round(d - a, 4)])
    print(f"   {a:8.4f}  {b:8.2f}  {int(c):4d}  {d:8.4f}  {d - a:+9.4f}")
out["hand"] = dict(s=round(s.item(), 5), amax=round(x.abs().max().item(), 4), rows=rows)

# ---------- 2) 位数 ----------
print(f"\n2) 整个 {W.shape[0]}×{W.shape[1]} 的矩阵共用一个缩放系数，不同位数的误差：")
print("   位数   整数范围        相对误差   信噪比 dB")
bits_rows = []
for b in [8, 6, 4, 3, 2]:
    Wq = quant_sym(W, b)
    qm = 2 ** (b - 1) - 1
    bits_rows.append([b, round(rel(Wq, W), 4), round(sqnr(Wq, W), 1)])
    print(f"   {b:3d}    {-qm:4d} ~ {qm:<4d}   {rel(Wq, W):10.4f}  {sqnr(Wq, W):9.1f}")
out["bits"] = bits_rows

# ---------- 3) 粒度 ----------
print("\n3) 都是 4 位，缩放系数的粒度不同（每个系数按 FP16 存，摊到每个权重上）：")
print("   粒度                  系数个数   每个权重多占   相对误差")
gran = []
for name, kw, n in [("整个矩阵一个", {}, 1), ("每行一个", {"dim": 1}, W.shape[0]),
                    ("每 64 个一个", {"group": 64}, W.numel() // 64), ("每 32 个一个", {"group": 32}, W.numel() // 32)]:
    Wq = quant_sym(W, 4, **kw)
    extra = n * 16 / W.numel()
    gran.append([name, n, round(extra, 3), round(rel(Wq, W), 4)])
    w = sum(2 if ord(c) > 0x2e80 else 1 for c in name)
    print(f"   {name}{' ' * (20 - w)}{n:8,}   {extra:8.3f} 位   {rel(Wq, W):9.4f}")
out["gran"] = gran

# ---------- 4) 离群值 ----------
W2 = W.clone()
W2[5, 7] = 10 * W.abs().max()                                      # 放进一个 10 倍大的数
mask = torch.ones_like(W, dtype=torch.bool)
mask[5, 7] = False
e_before = rel(quant_sym(W, 8)[mask], W[mask])
e_after = rel(quant_sym(W2, 8)[mask], W2[mask])
e_row = rel(quant_sym(W2, 8, dim=1)[mask], W2[mask])
e_row0 = rel(quant_sym(W, 8, dim=1)[mask], W[mask])
zero = (quant_sym(W2, 8)[mask] == 0).float().mean().item()
print("\n4) 在矩阵里放进一个 10 倍于最大值的数，其余权重的 8 位量化误差：")
print(f"   没有离群值：{e_before:.4f}；有离群值、整个矩阵一个系数：{e_after:.4f}（{zero:.0%} 的权重被量化成 0）")
print(f"   每行一个系数：没有离群值 {e_row0:.4f}，有离群值 {e_row:.4f}（只有离群值所在的那一行受影响）")
out["outlier"] = [round(e_before, 4), round(e_after, 4), round(e_row0, 4), round(e_row, 4), round(zero, 3)]

# ---------- 5) 非对称 ----------
acts = {}


def grab(m, i, o):                                                 # 钩子：记下这一层的输入（返回 None，不改输出）
    acts["a"] = i[0].detach()


model.blocks[1].mlp[2].register_forward_hook(grab)
with torch.no_grad():
    model(val[:1024].view(8, 128).to(dev))
A = acts["a"].float().cpu().flatten()
print(f"\n5) 第 1 块 MLP 里 GELU 之后的激活值：{A.numel():,} 个数，范围 {A.min():.3f} ~ {A.max():.3f}，"
      f"\n   负数占 {(A < 0).float().mean():.0%}，但最小只到 {A.min():.3f}")
asym = []
for b in [8, 4]:
    es, ea = rel(quant_sym(A, b), A), rel(quant_asym(A, b), A)
    asym.append([b, round(es, 4), round(ea, 4)])
    print(f"   {b} 位：对称量化相对误差 {es:.4f}，非对称 {ea:.4f}")
out["asym"] = dict(rows=asym, lo=round(A.min().item(), 3), hi=round(A.max().item(), 3))

# 网页用：权重的直方图
h = torch.histc(W, bins=61, min=-0.21, max=0.21)
out["hist"] = dict(lo=-0.21, hi=0.21, counts=[int(v) for v in h.tolist()], amax=round(W.abs().max().item(), 4))
if "--json" in sys.argv:
    with open(sys.argv[sys.argv.index("--json") + 1], "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
