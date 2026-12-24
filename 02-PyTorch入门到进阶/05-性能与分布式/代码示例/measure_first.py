"""阶段 05 第 2 章：先测量，再优化。
1) 朴素的训练循环里，一步的时间花在哪：取数据、前向、反向、优化器；
2) 优化阶梯：每次只改一处，看每步用时怎样变化。
python measure_first.py                   # 打印结果（约 2 分钟）
python measure_first.py --json data.json  # 同时把网页可视化用的数据存进文件"""
import json
import sys
from pathlib import Path

import torch

from common import batcher, dev, load_data, make_model

JSON = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
out = {}
chars, train, _ = load_data()
V, B, T = len(chars), 16, 256
train_gpu = train.to(dev)
arange_T = torch.arange(T, device=dev)


def gpu_batch(gen):
    """数据整个放在显存里，在 GPU 上随机取起点、一次索引切出 B 段。"""
    ix = torch.randint(len(train_gpu) - T - 1, (B, 1), device=dev, generator=gen)
    pos = ix + arange_T
    return train_gpu[pos], train_gpu[pos + 1]


def run(cfg, steps=60, warmup=10, phases=False):
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = cfg.get("tf32", False)
    model = make_model(V)
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, fused=cfg.get("fused", False))
    get = batcher(train, B, T, torch.Generator().manual_seed(0))
    gg = torch.Generator(device=dev).manual_seed(0)
    dt = cfg.get("dtype")
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
    acc = [0.0] * 4
    log, running = [], torch.zeros((), device=dev)
    for step in range(warmup + steps):
        if step == warmup:
            torch.cuda.synchronize()
            t0 = torch.cuda.Event(enable_timing=True)
            t0.record()
        if phases:
            ev[0].record()
        x, y = gpu_batch(gg) if cfg.get("gpu_data") else get()
        if phases:
            ev[1].record()
        with torch.autocast("cuda", dtype=dt or torch.float32, enabled=dt is not None):
            _, loss, _ = model(x, y)
        if phases:
            ev[2].record()
        loss.backward()
        if phases:
            ev[3].record()
        opt.step()
        opt.zero_grad(set_to_none=True)
        if phases:
            ev[4].record()
        if cfg.get("item_every_step", True):
            log.append(loss.item())                        # 每一步都把损失取回 CPU：会同步
        else:
            running += loss.detach()                       # 留在 GPU 上累加，需要时再取
            if (step + 1) % 50 == 0:
                log.append(running.item() / 50)
                running.zero_()
        if phases and step >= warmup:
            torch.cuda.synchronize()
            for i in range(4):
                acc[i] += ev[i].elapsed_time(ev[i + 1])
    t1 = torch.cuda.Event(enable_timing=True)
    t1.record()
    torch.cuda.synchronize()
    ms = t0.elapsed_time(t1) / steps
    torch.backends.cuda.matmul.allow_tf32 = False
    return ms, [a / steps for a in acc]


# 1) 朴素写法：每一步各阶段的用时
_, ph = run({}, steps=40, phases=True)
names = ["取数据（CPU 上拼批次再搬上 GPU）", "前向", "反向", "优化器更新"]
tot = sum(ph)
print(f"1) 朴素写法（FP32、每步 .item()），B={B}、T={T}，一步约 {tot:.1f} ms：")
for n, t in zip(names, ph):
    w = 34 - sum(2 if ord(c) > 127 else 1 for c in n)
    print(f"   {n}{' ' * w}{t:6.1f} ms  {t / tot:5.1%}")
out["total"] = round(tot, 1)                               # 和打印的精度相同
out["phases"] = [[n, round(t, 1), round(t / tot * 100, 1)] for n, t in zip(names, ph)]

# 2) 优化阶梯：每一级在上一级的基础上只改一处
LADDER = [
    ("朴素写法", {}),
    ("不再每步 .item()", {"item_every_step": False}),
    ("打开 TF32", {"item_every_step": False, "tf32": True}),
    ("BF16 自动混合精度", {"item_every_step": False, "tf32": True, "dtype": torch.bfloat16}),
    ("融合的 AdamW", {"item_every_step": False, "tf32": True, "dtype": torch.bfloat16, "fused": True}),
    ("数据放在显存里", {"item_every_step": False, "tf32": True, "dtype": torch.bfloat16, "fused": True, "gpu_data": True}),
]
print("\n2) 优化阶梯（每级在上一级基础上只改一处；60 步的平均）：")
lad = []
for name, cfg in LADDER:
    ms = round(run(cfg)[0], 1)
    lad.append([name, ms])
    w = 22 - sum(2 if ord(c) > 127 else 1 for c in name)
    print(f"   {name}{' ' * w}{ms:6.1f} ms/步  {B * T / ms:5.1f} 千词元/秒  是朴素写法的 {lad[0][1] / ms:.2f} 倍")
out["ladder"] = lad
if JSON:                                                   # 网页可视化用的数据
    Path(JSON).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
