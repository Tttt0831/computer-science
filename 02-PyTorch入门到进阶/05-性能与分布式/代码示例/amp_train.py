"""阶段 05 第 1 章：自动混合精度。
1) 矩阵乘法在 FP32、TF32、FP16、BF16 下的速度；
2) 同一个 GPT 用四种方式各训练 400 步：FP32、FP16 + GradScaler、FP16 不缩放、BF16。
python amp_train.py                   # 打印结果（约 4 分钟）
python amp_train.py --json data.json  # 同时把网页可视化用的数据存进文件"""
import json
import sys
from pathlib import Path

import torch

from common import MB, batcher, dev, gpu_time, load_data, make_model

JSON = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
out = {}


# 1) 矩阵乘法的吞吐量
N = 4096
a32, b32 = torch.randn(N, N, device=dev), torch.randn(N, N, device=dev)
mm = []
for name, dt, tf32 in [("FP32", torch.float32, False), ("TF32", torch.float32, True),
                       ("FP16", torch.float16, False), ("BF16", torch.bfloat16, False)]:
    torch.backends.cuda.matmul.allow_tf32 = tf32
    a, b = a32.to(dt), b32.to(dt)
    t = gpu_time(lambda: a @ b, n=20)
    err = ((a @ b).float() - a32.double().matmul(b32.double()).float()).abs().mean().item()
    mm.append([name, round(t, 2), round(2 * N ** 3 / t / 1e9, 2), err])
torch.backends.cuda.matmul.allow_tf32 = False
print(f"1) {N}×{N} 矩阵乘法          毫秒    TFLOP/s   和 FP64 结果的平均误差")
for name, t, tf, err in mm:
    print(f"   {name:<24}{t:7.2f}   {tf:6.2f}     {err:.2g}")
out["mm"] = mm
del a32, b32, a, b

# 2) 四种方式训练同一个模型
chars, train, val = load_data()
V, B, T, STEPS = len(chars), 16, 256, 400
MODES = [("FP32", None, False), ("FP16 + GradScaler", torch.float16, True),
         ("FP16 不缩放", torch.float16, False), ("BF16", torch.bfloat16, False)]
runs = []
for name, dt, scale in MODES:
    torch.manual_seed(0)
    model = make_model(V, p=0.0)       # 关掉 dropout：它在不同精度下用不同的随机数，会让曲线因随机性分开
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, betas=(0.9, 0.95), weight_decay=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=scale)
    get = batcher(train, B, T, torch.Generator().manual_seed(0))      # 四种方式看到完全相同的批次
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    losses, scales, skipped, zero = [], [], 0, None
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for step in range(1, STEPS + 1):
        x, y = get()
        if step == 51:
            ev[0].record()                                 # 前 50 步当作预热，不计时
        with torch.autocast("cuda", dtype=dt or torch.float32, enabled=dt is not None):
            _, loss, _ = model(x, y)
        scaler.scale(loss).backward()                      # 不启用时 scale() 原样返回
        scaler.unscale_(opt)
        if step == 200:                                    # 梯度里恰好等于 0 的比例
            g = torch.cat([q.grad.flatten() for q in model.parameters()])
            zero = (g == 0).float().mean().item()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if scale:
            before = scaler.get_scale()
        scaler.step(opt)                                   # 梯度里有 inf/nan 时跳过这一步
        scaler.update()
        if scale and scaler.get_scale() < before:
            skipped += 1
        opt.zero_grad(set_to_none=True)
        if step % 20 == 0:
            losses.append(round(loss.item(), 4))
            scales.append(scaler.get_scale() if scale else None)
    ev[1].record()
    torch.cuda.synchronize()
    ms = ev[0].elapsed_time(ev[1]) / (STEPS - 50)
    peak = torch.cuda.max_memory_allocated() / MB
    model.eval()
    ge = torch.Generator().manual_seed(1)
    gv = batcher(val, B, T, ge)
    with torch.no_grad(), torch.autocast("cuda", dtype=dt or torch.float32, enabled=dt is not None):
        vl = sum(model(*gv())[1].item() for _ in range(20)) / 20
    runs.append({"name": name, "ms": round(ms, 1), "peak": round(peak), "val": round(vl, 4),
                 "loss": losses, "scale": scales, "skipped": skipped, "zero": zero})
    print(f"\n2) {name}" if name == "FP32" else f"   {name}")
    if name == "FP32":
        print(f"   模型 {sum(p.numel() for p in model.parameters()):,} 个参数，B={B}，T={T}，各训练 {STEPS} 步")
    print(f"      每步 {ms:6.1f} ms   显存峰值 {peak:5.0f} MB   第 {STEPS} 步训练损失 {losses[-1]:.3f}"
        f"   验证损失 {vl:.3f}")
    print(f"      第 200 步梯度里恰好为 0 的比例 {zero:.3%}"
          + (f"；跳过 {skipped} 步，最终缩放系数 {scaler.get_scale():.0f}" if scale else ""))
    del model, opt
out["runs"] = runs
base = runs[0]
print("\n   相对 FP32：")
for r in runs[1:]:
    pad = 18 - sum(2 if ord(c) > 127 else 1 for c in r["name"])          # 汉字占两格
    print(f"      {r['name']}{' ' * pad}快 {base['ms'] / r['ms']:.2f} 倍，显存峰值是它的 {r['peak'] / base['peak']:.0%}")
if JSON:                                                   # 网页可视化用的数据
    Path(JSON).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
