"""阶段 06 第 3 章：预填充和解码，两种完全不同的负载。
模型：和 GPT-2 small 一样大小（1.24 亿个参数，BF16，随机权重）。
1) 预填充：一次处理 P 个词元，用时、每个词元的用时、算力利用率；
2) 解码一步：时间花在哪里（核函数个数、GPU 真正在忙的时间、CUDA Graph）；
3) 解码时把 B 个序列拼成一批：每步用时（单独测出输出层那一个矩阵乘法）、每秒生成的词元数；
4) 上下文变长时，解码一步的用时（要读的 KV 缓存变多）。
加 --json FILE 把画图用的数据存下来。"""
import json
import sys

import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile

from common import dev, gpu_time
from llm_infer import BW, PEAK, GraphedDecode, KVCache, decode_step, forward_cached, gpt2_small

model = gpt2_small()
c = model.cfg
N = sum(p.numel() for p in model.parameters())                      # 词元嵌入和输出层共用
N_blk = sum(p.numel() for p in model.blocks.parameters())
W_BYTES = (N - model.pos.weight.numel()) * 2                         # 每步要读的权重（BF16）
KV_TOK = 2 * c["L"] * c["E"] * 2                                     # 每个词元的 KV 缓存字节数
g = torch.Generator(device=dev).manual_seed(0)
x = torch.randint(c["V"], (64, 1024), device=dev, generator=g)
J = {"N": N, "w_bytes": W_BYTES, "kv_tok": KV_TOK, "bw": BW, "peak": PEAK}
cache = KVCache(model, 1)
for _ in range(20):                                                   # 预热
    forward_cached(model, x[:1, :512], cache, 0)

# ---------- 1) 预填充 ----------
print(f"1) 预填充：一次处理 P 个词元（B = 1，只算最后一个位置的打分）。模型 {N / 1e6:.1f}M 个参数")
print("        P     用时 ms   每个词元 μs    TFLOP/s   占峰值")
pre = []
for P in [1, 16, 64, 128, 256, 512, 1024]:
    t = gpu_time(lambda: forward_cached(model, x[:1, :P], cache, 0, last_only=True), n=20)
    flops = 2 * N_blk * P + 4 * c["L"] * P * P * c["E"] + 2 * c["V"] * c["E"]
    tf = flops / t / 1e9
    pre.append([P, round(t, 3), round(tf, 3)])
    print(f"   {P:6d}   {t:8.2f}   {t / P * 1000:10.1f}   {tf:8.2f}   {tf / PEAK:6.0%}")
J["prefill"] = pre

# ---------- 2) 解码一步花在哪里 ----------
pos0 = 511
forward_cached(model, x[:1, :pos0], cache, 0)
tok, pos = x[:1, pos0:pos0 + 1], torch.tensor([pos0], device=dev)
t_eager = gpu_time(lambda: forward_cached(model, tok, cache, pos0), n=100)
with profile(activities=[ProfilerActivity.CUDA]) as prof:
    forward_cached(model, tok, cache, pos0)
    torch.cuda.synchronize()
kern = [e for e in prof.events() if e.device_type.name == "CUDA"]
busy = sum(e.device_time for e in kern) / 1000
cache2 = KVCache(model, 1, Tmax=512)
gd = GraphedDecode(model, cache2, 1)
t_graph = gpu_time(lambda: gd(tok, pos), n=200)
lb = (W_BYTES + 512 * KV_TOK) / BW / 1e6
print(f"\n2) 解码一步（B = 1，上下文 512）：")
print(f"   一步发射 {len(kern)} 个核函数，GPU 真正在算的时间合计 {busy:.2f} ms")
print(f"   逐个发射（普通的 PyTorch）：      {t_eager:5.2f} ms")
print(f"   录成 CUDA Graph 再重放：          {t_graph:5.2f} ms")
print(f"   下限：读一遍权重 {W_BYTES / 1e6:.0f} MB 和 KV 缓存 {512 * KV_TOK / 1e6:.0f} MB，"
      f"按 {BW} GB/s 要 {lb:.2f} ms")
J["step"] = {"kernels": len(kern), "busy": round(busy, 3), "eager": round(t_eager, 3),
             "graph": round(t_graph, 3), "lb": round(lb, 3)}
del cache2, gd

# ---------- 3) 拼批解码 ----------
print("\n3) B 个序列一起解码（CUDA Graph，上下文 512）：")
print("      B    每步 ms   其中输出层 ms   词元/秒   KV 缓存 MB   强度 FLOP/字节")
dec = []
for B in [1, 2, 4, 8, 16, 32, 64]:
    cb = KVCache(model, B, Tmax=512)
    gb = GraphedDecode(model, cb, B)
    t = gpu_time(lambda: gb(x[:B, :1], torch.full((B,), pos0, device=dev)), n=100)
    h = torch.randn(B, c["E"], device=dev, dtype=torch.bfloat16)
    t_head = gpu_time(lambda: F.linear(h, model.head.weight), n=100)   # 50257 × 768 的乘法
    kv = B * 512 * KV_TOK
    ai = B * (2 * N_blk + 2 * c["V"] * c["E"] + 4 * c["L"] * 512 * c["E"]) / (W_BYTES + kv)
    dec.append([B, round(t, 3), round(t_head, 3), round(B / t * 1000), round(kv / 1e6)])
    print(f"   {B:4d}   {t:7.2f}   {t_head:12.2f}   {B / t * 1000:7.0f}   {kv / 1e6:9.0f}"
          f"   {ai:8.1f}")
    del cb, gb
J["decode"] = dec
print(f"   本机的拐点：{PEAK} TFLOP/s ÷ {BW} GB/s ≈ {PEAK * 1000 / BW:.0f} FLOP/字节")

# ---------- 4) 上下文变长 ----------
print("\n4) B = 32，上下文从 128 变到 1024（CUDA Graph）：")
print("     上下文   每步 ms   KV 缓存 MB   权重 MB")
ctx = []
for T in [128, 256, 512, 768, 1024]:
    cb = KVCache(model, 32, Tmax=T)
    gb = GraphedDecode(model, cb, 32)
    t = gpu_time(lambda: gb(x[:32, :1], torch.full((32,), T - 1, device=dev)), n=100)
    ctx.append([T, round(t, 3), round(32 * T * KV_TOK / 1e6)])
    print(f"   {T:7d}   {t:7.2f}   {32 * T * KV_TOK / 1e6:9.0f}   {W_BYTES / 1e6:7.0f}")
    del cb, gb
J["ctx"] = ctx

if "--json" in sys.argv:
    with open(sys.argv[sys.argv.index("--json") + 1], "w", encoding="utf-8") as f:
        json.dump({"prefill_decode": J}, f, ensure_ascii=False)
