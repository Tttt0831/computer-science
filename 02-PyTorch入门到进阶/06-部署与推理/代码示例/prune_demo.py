"""阶段 06 第 2 章：剪枝。和 qat_demo.py 同一个 MLP（784 → 256 → 128 → 10）。
1) 非结构化剪枝：把所有权重里绝对值最小的一部分置零（三层一起排），剪完直接测、再训练 1 轮后测；
2) 结构化剪枝：把第一个隐藏层的 256 个神经元砍掉一部分（矩阵真的变小）；
3) 速度：90% 是零的矩阵，乘起来并不比原来快。
python prune_demo.py                   # 打印结果
python prune_demo.py --json data.json  # 同时把网页可视化用的数据存进文件"""
import copy
import json
import sys

import torch
from torch import nn

from common import accuracy, dev, gpu_time, load_fmnist, train_classifier

Xtr, Ytr = load_fmnist(True)
Xte, Yte = load_fmnist(False)


def mlp(h1=256):
    return nn.Sequential(nn.Flatten(), nn.Linear(784, h1), nn.ReLU(), nn.Linear(h1, 128), nn.ReLU(), nn.Linear(128, 10)).to(dev)


base = train_classifier(mlp(), Xtr, Ytr, epochs=5)
acc0 = accuracy(base, Xte, Yte)
lins = lambda m: [x for x in m.modules() if isinstance(x, nn.Linear)]
n_w = sum(l.weight.numel() for l in lins(base))
acc_more = accuracy(train_classifier(copy.deepcopy(base), Xtr, Ytr, epochs=1, lr=5e-4, seed=1), Xte, Yte)
print(f"1) 原模型：{n_w:,} 个权重，测试准确率 {acc0:.4f}；不剪、同样再训练 1 轮：{acc_more:.4f}")
print("   剪掉的比例   剩下的权重   剪完直接测   再训练 1 轮")


def magnitude_masks(m, sparsity):
    allw = torch.cat([l.weight.detach().abs().flatten() for l in lins(m)])
    thr = allw.kthvalue(int(sparsity * len(allw))).values           # 全局阈值
    return [(l.weight.detach().abs() > thr).float() for l in lins(m)]


def apply(m, masks):
    with torch.no_grad():
        for l, mk in zip(lins(m), masks):
            l.weight.mul_(mk)
    return m


un = []
for sp in [0.5, 0.7, 0.8, 0.9, 0.95, 0.98]:
    m = copy.deepcopy(base)
    masks = magnitude_masks(m, sp)
    a1 = accuracy(apply(m, masks), Xte, Yte)
    m = train_classifier(m, Xtr, Ytr, epochs=1, lr=5e-4, seed=1, step_hook=lambda mm: apply(mm, masks))
    a2 = accuracy(m, Xte, Yte)
    left = int(sum(mk.sum().item() for mk in masks))
    per_layer = [round(mk.mean().item(), 3) for mk in masks]
    un.append([sp, left, round(a1, 4), round(a2, 4), per_layer])
    print(f"   {sp:8.0%}  {left:12,}  {a1:11.4f}  {a2:11.4f}")
print("   各层留下的比例（剪掉 90% 时）：" + "，".join(f"{v:.1%}" for v in un[3][4]))

print("\n2) 结构化剪枝：第一个隐藏层只留 L2 范数最大的 k 个神经元")
print("     k     参数个数   剪完直接测   再训练 1 轮")
st = []
for k in [256, 128, 64, 32]:
    W1, b1, W2 = base[1].weight.detach(), base[1].bias.detach(), base[3].weight.detach()
    keep = W1.norm(dim=1).topk(k).indices.sort().values
    m = mlp(k)
    with torch.no_grad():
        m[1].weight.copy_(W1[keep]); m[1].bias.copy_(b1[keep])
        m[3].weight.copy_(W2[:, keep]); m[3].bias.copy_(base[3].bias)
        m[5].load_state_dict(base[5].state_dict())
    a1 = accuracy(m, Xte, Yte)
    a2 = accuracy(train_classifier(m, Xtr, Ytr, epochs=1, lr=5e-4, seed=1), Xte, Yte) if k < 256 else a1
    n = sum(p.numel() for p in m.parameters())
    st.append([k, n, round(a1, 4), round(a2, 4)])
    print(f"   {k:4d}  {n:10,}  {a1:11.4f}  {a2:11.4f}")

x = Xte[:8192]
dense = base.eval()
sparse90 = apply(copy.deepcopy(base), magnitude_masks(base, 0.9)).eval()
small = mlp(64).eval()
with torch.inference_mode():
    t = [gpu_time(lambda: m(x), n=50) for m in [dense, sparse90, small]]
print("\n3) GPU 上前向 8192 张图的用时：")
print(f"   原模型 {t[0]:.3f} ms；非结构化剪掉 90%（矩阵形状不变）{t[1]:.3f} ms；"
      f"\n   结构化只留 64 个神经元 {t[2]:.3f} ms")

out = dict(acc0=round(acc0, 4), acc_more=round(acc_more, 4), n_w=n_w, un=un, st=st, t=[round(v, 3) for v in t])
if "--json" in sys.argv:
    with open(sys.argv[sys.argv.index("--json") + 1], "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
