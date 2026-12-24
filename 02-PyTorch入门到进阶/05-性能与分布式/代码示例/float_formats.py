"""阶段 05 第 1 章：FP32、FP16、BF16 各能表示什么，为什么混合精度要“损失缩放”和“FP32 主权重”。
python float_formats.py                   # 打印结果
python float_formats.py --json data.json  # 同时把网页可视化用的数据存进文件"""
import json
import math
import sys
from pathlib import Path

import torch

from common import HERE, batcher, dev, load_data
from gpt import GPT

JSON = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
F32, F16, BF16 = torch.float32, torch.float16, torch.bfloat16
NAMES = {F32: "FP32", F16: "FP16", BF16: "BF16"}
BITS = {F32: (8, 23), F16: (5, 10), BF16: (8, 7)}          # (指数位, 尾数位)，另有 1 个符号位
out = {}


# 1) 三种格式的范围和精度
print("1) 格式   符号+指数+尾数   最大值      最小正规数   最小次正规数   1 附近的间隔")
fmt = []
for dt in (F32, F16, BF16):
    fi = torch.finfo(dt)
    e, m = BITS[dt]
    sub = fi.tiny * 2.0 ** -m                                # 次正规数：指数全 0 时，最小的那一个
    fmt.append([NAMES[dt], e, m, fi.max, fi.tiny, sub, fi.eps])
    mx = f"{fi.max:.0f}" if fi.max < 1e6 else f"{fi.max:.4g}"
    print(f"   {NAMES[dt]:<6} {f'1 + {e} + {m}':<17}{mx:<12}{fi.tiny:<13.4g}{sub:<15.4g}2^-{m}")
out["fmt"] = fmt


# 2) 几个例子
def show(v, dt):
    return f"{torch.tensor(v, dtype=F32).to(dt).item():.9g}"


print("\n2) 把同一个数存进三种格式：")
ex = [("0.1", 0.1), ("1 + 0.0001", 1.0001), ("70000", 70000.0), ("1e-8", 1e-8)]
rows = []
for name, v in ex:
    r = [show(v, dt) for dt in (F32, F16, BF16)]
    rows.append([name] + r)
    print(f"   {name:<11} FP32 {r[0]:<15} FP16 {r[1]:<13} BF16 {r[2]}")
out["examples"] = rows

print("\n   把 0.0001 累加 10000 次（正确答案是 1）：")
acc = []
for dt in (F32, F16, BF16):
    s, hist = torch.zeros((), dtype=dt), []
    d = torch.tensor(1e-4, dtype=dt)
    for i in range(1, 10001):
        s = s + d
        if i % 250 == 0:
            hist.append(round(s.item(), 6))
    acc.append(hist)
    print(f"   {NAMES[dt]:<6} 结果 {s.item():.6g}")
out["accum"] = acc
print("   原因：和越大，相邻两个可表示数的间隔越大；")
print("   间隔的一半超过 0.0001 以后，再加上去就被舍入掉了。")
print("   同样的事发生在参数更新上：权重 1.0、更新量 1e-4，在 FP16 里 1.0 + 1e-4 还是 1.0。")

# 3) 真实的梯度有多小：用阶段 04 训练好的小 GPT 在一个批次上算一次梯度
ck = torch.load(HERE.parents[1] / "04-CNN与Transformer" / "代码示例" / "tiny_gpt.pt", map_location=dev)
model = GPT(**ck["cfg"]).to(dev)
model.load_state_dict(ck["model"])
chars, train, _ = load_data()
assert chars == ck["chars"]
x, y = batcher(train, 32, 128, torch.Generator().manual_seed(0))()
torch.manual_seed(0)                                       # 训练模式下有 dropout：固定随机数，结果才可重复
model(x, y)[1].backward()
g = torch.cat([p.grad.flatten() for p in model.parameters()]).abs().float()
g = g[g > 0]
tiny16, sub16 = torch.finfo(F16).tiny, torch.finfo(F16).tiny * 2.0 ** -10
lg = g.log2()
lo, hi = -40, 0
hist = torch.histc(lg.clamp(lo, hi - 1e-3), bins=hi - lo, min=lo, max=hi).tolist()
print(f"\n3) 训练好的小 GPT（阶段 04）一个批次的梯度，{g.numel():,} 个非零元素：")
print(f"   绝对值的中位数 {g.median().item():.3g}，最大 {g.max().item():.3g}，最小 {g.min().item():.3g}")
grad = {"hist": [int(h) for h in hist], "lo": lo, "scales": []}
for k in [0, 8, 16]:
    s = 2.0 ** k
    gs = g * s
    zero = (gs < sub16 / 2).float().mean().item()                  # 舍入到 0
    subn = ((gs >= sub16 / 2) & (gs < tiny16)).float().mean().item()  # 落在次正规数区间，有效位数变少
    over = (gs > torch.finfo(F16).max).float().mean().item()
    grad["scales"].append([k, zero, subn, over])
    print(f"   乘以 2^{k:<2} 后转成 FP16：变成 0 的 {zero:7.3%}，落进次正规数的 {subn:7.3%}，溢出的 {over:.3%}")
out["grad"] = grad
if JSON:                                                   # 网页可视化用的数据
    Path(JSON).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
