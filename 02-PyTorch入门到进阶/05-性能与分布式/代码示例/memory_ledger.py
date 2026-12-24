"""阶段 05 第 1 章：训练一步时，显存都用在了哪里。
python memory_ledger.py                   # 打印结果
python memory_ledger.py --json data.json  # 同时把网页可视化用的数据存进文件"""
import json
import sys
from pathlib import Path
from collections import defaultdict

import torch

from common import CFG, MB, batcher, load_data, make_model

JSON = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
torch.manual_seed(0)
chars, train, _ = load_data()
V = len(chars)
mem = lambda: torch.cuda.memory_allocated() / MB


def pad(s, w):
    """按显示宽度补空格：汉字占 2 格，字母数字占 1 格。"""
    return s + " " * (w - sum(2 if ord(c) > 127 else 1 for c in s))


# 1) 一步训练的各个阶段，显存怎样变化
B, T = 16, CFG["T"]
get = batcher(train, B, T, torch.Generator().manual_seed(0))
w = torch.ones(8, 8, device="cuda", requires_grad=True)
(w @ w).sum().backward()                                   # 先让 cuBLAS 分配好工作区（前向、反向各约 8 MB），不算进账本
del w
base = mem()
model = make_model(V)
n = sum(p.numel() for p in model.parameters())
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
x, y = get()
stages = [["模型搬上 GPU", mem() - base]]
torch.cuda.reset_peak_memory_stats()
_, loss, _ = model(x, y)
stages.append(["前向之后", mem() - base])
loss.backward()
stages.append(["反向之后", mem() - base])
opt.step()
stages.append(["优化器更新之后", mem() - base])
peak1 = torch.cuda.max_memory_allocated() / MB - base
opt.zero_grad(set_to_none=True)
stages.append(["梯度清空之后", mem() - base])
torch.cuda.reset_peak_memory_stats()
_, loss, _ = model(x, y)
loss.backward()
opt.step()
opt.zero_grad(set_to_none=True)
peak2 = torch.cuda.max_memory_allocated() / MB - base
print(f"1) 模型 E={CFG['E']}、L={CFG['L']}、T={T}，参数 {n:,} 个；批次 B={B}，AdamW")
print(f"   权重 {n * 4 / MB:.1f} MB，梯度 {n * 4 / MB:.1f} MB，Adam 的两份状态 {n * 8 / MB:.1f} MB（每个参数 16 字节）")
for name, m in stages:
    print(f"   {pad(name, 16)}已分配 {m:7.1f} MB")
print(f"   第 1 步的峰值 {peak1:.1f} MB；之后每一步的峰值 {peak2:.1f} MB")
print(f"   PyTorch 向驱动预留了 {torch.cuda.memory_reserved() / MB:.0f} MB（缓存起来反复使用，nvidia-smi 看到的是这个数）")


# 2) 前向时为反向保存了哪些张量：按模块类型分类
LABEL = {"Embedding": "嵌入", "LayerNorm": "LayerNorm", "Linear": "线性层", "GELU": "GELU",
         "Dropout": "Dropout 掩码", "CausalSelfAttention": "注意力（SDPA）", "GPT": "输出与损失"}
stack, saved, seen = [], defaultdict(int), set()
params = {p.data_ptr() for p in model.parameters()}


def pack(t):
    key = (t.untyped_storage().data_ptr(), t.dtype)
    if t.device.type == "cuda" and key[0] not in params and key not in seen:
        seen.add(key)
        saved[LABEL.get(stack[-1], stack[-1])] += t.untyped_storage().nbytes()
    return t


def enter(m, args):
    stack.append(type(m).__name__)


def leave(m, args, out):
    stack.pop()                                            # 钩子不返回值，否则会替换掉模块的输出


hooks = []
for m in model.modules():
    hooks += [m.register_forward_pre_hook(enter), m.register_forward_hook(leave)]
before = mem()
with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
    _, loss, _ = model(x, y)
act = mem() - before
loss.backward()
model.zero_grad(set_to_none=True)
for h in hooks:
    h.remove()
total = sum(saved.values()) / MB
print(f"\n2) B={B} 时前向保存给反向用的张量（激活值）共 {total:.1f} MB，前向前后显存差 {act:.1f} MB：")
for k, v in sorted(saved.items(), key=lambda kv: -kv[1]):
    print(f"   {pad(k, 16)}{v / MB:7.1f} MB  {v / MB / total:5.1%}")
print(f"   其中输出层的打分 B×T×V = {B}×{T}×{V}，一份 FP32 就是 {B * T * V * 4 / MB:.1f} MB")
out = {"n": n, "B": B, "stages": [[s, round(m, 1)] for s, m in stages], "peak": round(peak2, 1),
       "saved": [[k, round(v / MB, 1)] for k, v in sorted(saved.items(), key=lambda kv: -kv[1])]}

# 3) 批次越大，激活值越多；模型状态不变
del opt
rows = []
for B in [4, 8, 16, 32, 64]:
    get = batcher(train, B, T, torch.Generator().manual_seed(0))
    model.zero_grad(set_to_none=True)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    try:
        for _ in range(2):
            torch.cuda.reset_peak_memory_stats()
            x, y = get()
            before = mem()
            _, loss, _ = model(x, y)
            a = mem() - before
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
        rows.append([B, round(a, 1), round(torch.cuda.max_memory_allocated() / MB - base, 1)])
    except torch.OutOfMemoryError:
        rows.append([B, None, None])
    del opt, x, y, loss
    torch.cuda.empty_cache()
print("\n3) 不同批次大小（模型状态 = 权重 + 梯度 + Adam，固定不变）：")
for B, a, pk in rows:
    print(f"   B={B:>2}  激活值 {a:7.1f} MB   一步的峰值 {pk:7.1f} MB" if a else f"   B={B:>2}  显存不够（OutOfMemoryError）")
out["batch"] = rows
if JSON:                                                   # 网页可视化用的数据
    Path(JSON).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
