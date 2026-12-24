"""阶段 05 第 1 章：显存不够时的两个办法。
1) 梯度累积：4 个小批次（各 8 段）累加梯度，等价于 1 个 32 段的大批次；
2) 激活检查点：前向时只保存每个块的输入，反向时重算块内部，用时间换显存。
python accum_ckpt.py                   # 打印结果
python accum_ckpt.py --json data.json  # 同时把网页可视化用的数据存进文件"""
import json
import sys
from pathlib import Path

import torch
from torch.utils.checkpoint import checkpoint

from common import MB, batcher, dev, load_data, make_model

JSON = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
out = {}
chars, train, _ = load_data()
V, T = len(chars), 256
torch.manual_seed(0)
model = make_model(V, p=0.0)                               # 关掉 dropout，两种做法才能逐元素比较
x, y = batcher(train, 32, T, torch.Generator().manual_seed(0))()


def grads():
    g = torch.cat([p.grad.flatten() for p in model.parameters()])
    model.zero_grad(set_to_none=True)
    return g


# 1) 梯度累积
torch.cuda.reset_peak_memory_stats()
model(x, y)[1].backward()                                  # 一次算 32 段
g_big = grads()
peak_big = torch.cuda.max_memory_allocated() / MB
torch.cuda.reset_peak_memory_stats()
K = 4
for xs, ys in zip(x.chunk(K), y.chunk(K)):                 # 分 4 次，每次 8 段
    (model(xs, ys)[1] / K).backward()                      # 除以 K：损失是平均值，梯度也要是平均值
g_acc = grads()
peak_acc = torch.cuda.max_memory_allocated() / MB
for xs, ys in zip(x.chunk(K), y.chunk(K)):
    model(xs, ys)[1].backward()                            # 常见错误：忘了除以 K
g_wrong = grads()
rel = lambda a: ((a - g_big).norm() / g_big.norm()).item()
print(f"1) 一次 32 段 vs 4 次 × 8 段累积（{g_big.numel():,} 个梯度元素）：")
print(f"   相对误差 {rel(g_acc):.1e}（只是浮点运算顺序不同）；忘了除以 4：梯度是原来的 {g_wrong.norm().item() / g_big.norm().item():.2f} 倍")
print(f"   显存峰值：一次 32 段 {peak_big:.0f} MB，4 × 8 段 {peak_acc:.0f} MB")
out["accum"] = {"rel": rel(g_acc), "wrong": g_wrong.norm().item() / g_big.norm().item(), "peak": [round(peak_big), round(peak_acc)]}
del g_big, g_acc, g_wrong


# 2) 激活检查点
def forward_ckpt(idx, targets):
    """和 GPT.forward 一样，只是每个块都包在 checkpoint 里。"""
    h = model.tok(idx) + model.pos(torch.arange(idx.shape[1], device=dev))
    for b in model.blocks:
        h, _ = checkpoint(b, h, use_reentrant=False)       # 只留下 h，块内部反向时重算
    logits = model.head(model.ln(h))
    return torch.nn.functional.cross_entropy(logits.view(-1, V), targets.view(-1))


opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
rows = []
print("\n2) 每步用时和显存峰值（含权重、梯度、Adam 状态）：")
print("   批次    FP32                 BF16                 BF16 + 激活检查点")
for B in [32, 64, 128]:
    get = batcher(train, B, T, torch.Generator().manual_seed(0))
    row = [B]
    for dt, ck in [(None, False), (torch.bfloat16, False), (torch.bfloat16, True)]:
        torch.cuda.empty_cache()
        try:
            ev = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            for step in range(8):
                if step == 3:
                    torch.cuda.reset_peak_memory_stats()
                    ev[0].record()
                xb, yb = get()
                with torch.autocast("cuda", dtype=dt or torch.float32, enabled=dt is not None):
                    loss = forward_ckpt(xb, yb) if ck else model(xb, yb)[1]
                loss.backward()
                opt.step()
                opt.zero_grad(set_to_none=True)
            ev[1].record()
            torch.cuda.synchronize()
            row.append([round(ev[0].elapsed_time(ev[1]) / 5, 1), round(torch.cuda.max_memory_allocated() / MB)])
        except torch.OutOfMemoryError:
            loss = None
            opt.zero_grad(set_to_none=True)
            row.append(None)
    rows.append(row)
    cell = lambda c: f"{c[0]:6.1f} ms {c[1]:5d} MB" if c else "显存不够" + " " * 10   # 和数字格子一样宽（汉字占两格）
    print(f"   {B:>4}    " + "    ".join(cell(c) for c in row[1:]))
out["ckpt"] = rows
if JSON:                                                   # 网页可视化用的数据
    Path(JSON).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
