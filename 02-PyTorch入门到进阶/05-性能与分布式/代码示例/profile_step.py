"""阶段 05 第 2 章：用 torch.profiler 看清一步训练里的每个算子和核函数。
模型和第 1 章相同，用优化阶梯最后一级的写法（BF16、融合 AdamW、数据在显存里）。
python profile_step.py                   # 打印结果，并把时间线存成 trace.json（可用 https://ui.perfetto.dev 打开）
python profile_step.py --json data.json  # 同时把网页可视化用的数据存进文件"""
import json
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile, record_function, schedule

from common import dev, load_data, make_model

JSON = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
chars, train, _ = load_data()
V, B, T = len(chars), 16, 256
torch.manual_seed(0)
model = make_model(V)
opt = torch.optim.AdamW(model.parameters(), lr=6e-4, fused=True)
data = train.to(dev)
gg = torch.Generator(device=dev).manual_seed(0)
ar = torch.arange(T, device=dev)


def step():
    ix = torch.randint(len(data) - T - 1, (B, 1), device=dev, generator=gg) + ar
    with record_function("forward"):            # 名字用英文：导出 trace 时中文名在 Windows 上会丢失
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, loss, _ = model(data[ix], data[ix + 1])
    with record_function("backward"):
        loss.backward()
    with record_function("optimizer"):
        opt.step()
        opt.zero_grad(set_to_none=True)


for _ in range(5):                                         # 预热
    step()
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
             schedule=schedule(wait=0, warmup=2, active=3, repeat=1)) as prof:
    for _ in range(5):
        with record_function("step"):
            step()
        prof.step()

# 1) 按算子汇总（PyTorch 层面的 aten:: 运算，按 GPU 上的自身用时排序）
ka = sorted((e for e in prof.key_averages() if e.key.startswith("aten::") and e.self_device_time_total > 0),
            key=lambda e: -e.self_device_time_total)
tot = sum(e.self_device_time_total for e in ka)
print(f"1) 3 步里 GPU 上的用时，按算子排序（共 {tot / 3000:.1f} ms/步）：")
print("   算子                                    每步 ms    占比   每步调用次数")
for e in ka[:10]:
    print(f"   {e.key[:38]:<38} {e.self_device_time_total / 3000:7.2f}  {e.self_device_time_total / tot:6.1%}  {e.count / 3:6.0f}")

# 2) 核函数时间线：从导出的 trace 里取出最后一步的每个核函数
trace = Path(tempfile.gettempdir()) / "trace.json"
prof.export_chrome_trace(str(trace))
ev = json.loads(trace.read_text(encoding="utf-8"))["traceEvents"]
# 每个核函数都有一个 correlation 编号，对应 CPU 上发射它的那次调用；按发射时刻把核函数分到各步、各阶段
launch = {e["args"]["correlation"]: e["ts"] for e in ev if e.get("cat") == "cuda_runtime" and "correlation" in e.get("args", {})}
cpu = [e for e in ev if e.get("cat") == "user_annotation"]
last = max((e for e in cpu if e["name"] == "step"), key=lambda e: e["ts"])
inside = lambda e, t: e["ts"] <= t < e["ts"] + e["dur"]
kern = sorted((e for e in ev if e.get("cat") == "kernel" and inside(last, launch.get(e["args"].get("correlation"), -1))),
              key=lambda e: e["ts"])
PH = {"forward": "前向", "backward": "反向", "optimizer": "优化器"}
ranges = [e for e in cpu if e["name"] in PH and inside(last, e["ts"])]
which = lambda k: next((PH[r["name"]] for r in ranges if inside(r, launch[k["args"]["correlation"]])), "其他")
s0 = kern[0]["ts"]
s1 = max(k["ts"] + k["dur"] for k in kern)


def cat(name):
    n = name.lower()
    if "fmha" in n or "attention" in n:
        return "注意力"
    if "gemm" in n or "cutlass" in n or "xmma" in n or "s16816" in n:
        return "矩阵乘法"
    if "layer_norm" in n or "layernorm" in n:
        return "LayerNorm"
    if "softmax" in n or "nll_loss" in n or "cross_entropy" in n:
        return "softmax 与损失"
    if "adam" in n:
        return "优化器"
    if "elementwise" in n or "vectorized" in n or "unrolled" in n:
        return "逐元素"
    return "其他"


busy, byph = defaultdict(float), defaultdict(float)
for k in kern:
    busy[cat(k["name"])] += k["dur"]
    byph[which(k)] += k["dur"]
span = s1 - s0
gpu = sum(busy.values())
pad = lambda t, w: t + " " * (w - sum(2 if ord(c) > 127 else 1 for c in t))
print(f"\n2) 最后一步：{len(kern)} 个核函数，首尾跨度 {span / 1000:.1f} ms，GPU 忙碌 {gpu / 1000:.1f} ms（{gpu / span:.0%}）")
print("   按阶段：" + "，".join(f"{ph} {byph[ph] / 1000:.1f} ms" for ph in PH.values()))
for c, t in sorted(busy.items(), key=lambda kv: -kv[1]):
    print(f"   {pad(c, 16)}{t / 1000:6.2f} ms  {t / gpu:5.1%}  {sum(cat(k['name']) == c for k in kern):4d} 个核函数")
print(f"   时间线已保存到 {trace.name}（在系统临时目录里），可以拖进 ui.perfetto.dev 查看")
if JSON:                                                   # 网页可视化用的数据
    out = {"top": [[e.key, round(e.self_device_time_total / 3000, 2), round(e.count / 3)] for e in ka[:10]],
           "span": round(span), "busy": {c: round(t) for c, t in busy.items()}, "ph": {k: round(v) for k, v in byph.items()},
           "kern": [[round(k["ts"] - s0, 1), round(k["dur"], 1), cat(k["name"]), which(k), k["name"][:70]] for k in kern]}
    Path(JSON).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
