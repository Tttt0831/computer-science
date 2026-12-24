"""阶段 06 第 3 章：大模型推理的显存账本。
1) 每个词元的 KV 缓存有多大：2（k 和 v）× 层数 × KV 头数 × 每头维数 × 每个数的字节数；
2) 在 GPU 上分配一块缓存，看实际占用和公式是否一致；
3) 一张 24 GB 或 80 GB 的卡：放下权重以后，还能放多少个词元的 KV 缓存，多少个 4K 长度的请求；
4) 解码一步的时间下限：权重和这一批的 KV 缓存都要读一遍。
模型的层数、头数取自各自公开的配置文件；显卡带宽取自厂商公布的规格。
这里 1 KB = 1024 字节，1 GB = 10^9 字节。加 --json FILE 把画图用的数据存下来。"""
import json
import sys

import torch

from llm_infer import KVCache, gpt2_small

# 名字, 参数量, 层数, 注意力头数, KV 头数, 每头维数
MODELS = [
    ("GPT-2 small", 124e6, 12, 12, 12, 64),
    ("Llama-2-7B", 6.74e9, 32, 32, 32, 128),
    ("Llama-2-13B", 13.0e9, 40, 40, 40, 128),
    ("Falcon-7B", 7.22e9, 32, 71, 1, 64),
    ("Llama-3-8B", 8.03e9, 32, 32, 8, 128),
    ("Llama-3-70B", 70.6e9, 80, 64, 8, 128),
]
KB, GB = 1024, 1e9


def kv_per_token(L, kvh, d, nbytes=2):
    return 2 * L * kvh * d * nbytes


# ---------- 1) 每个词元多少字节 ----------
print("1) 每个词元的 KV 缓存（BF16）：2 × 层数 × KV 头数 × 每头维数 × 2 字节")
print("   模型          层数  头数  KV 头数  每头维数   每词元 KB   4K 词元 GB   权重 GB")
J = {"models": []}
for name, n, L, H, kvh, d in MODELS:
    kv = kv_per_token(L, kvh, d)
    J["models"].append({"name": name, "n": n, "L": L, "H": H, "kvh": kvh, "d": d, "kv": kv})
    print(f"   {name:<12}  {L:4d}  {H:4d}  {kvh:7d}  {d:8d}  {kv / KB:10.0f}"
          f"  {4096 * kv / GB:11.2f}  {n * 2 / GB:8.1f}")

# ---------- 2) 公式对不对 ----------
model = gpt2_small()
torch.cuda.synchronize()
before = torch.cuda.memory_allocated()
cache = KVCache(model, 8, Tmax=1024)
used = torch.cuda.memory_allocated() - before
calc = 8 * 1024 * kv_per_token(12, 12, 64)
print(f"\n2) GPT-2 small 大小的模型，8 个序列 × 1024 个位置的缓存："
      f"\n   公式 {calc:,d} 字节，实际多占了 {used:,d} 字节，一致：{used == calc}")
J["check"] = [calc, used]
del cache, model

# ---------- 3) 一张卡能放多少 ----------
CARDS = [("24 GB", 24, 1008), ("80 GB", 80, 2039)]    # 容量和带宽：RTX 4090、A100 80GB 的规格
FMTS = [("BF16", 2.0), ("INT4", 0.5 + 2 / 128)]         # INT4 每 128 个数一个 FP16 系数
print("\n3) 权重放上去以后，剩下的显存能放多少词元（按 90% 可用）：")
print("   显卡   模型          权重   权重 GB   剩下 GB     能放的词元   4K 请求数")
cap = []
for cname, cg, _ in CARDS:
    for name, n, L, H, kvh, d in [MODELS[i] for i in (1, 4, 5)]:
        for fname, bpw in FMTS:
            w = n * bpw / GB
            left = cg * 0.9 - w
            if left <= 0:
                print(f"   {cname}  {name:<12}  {fname}  {w:7.1f}   放不下")
                continue
            toks = left * GB / kv_per_token(L, kvh, d)
            cap.append([cname, name, fname, round(w, 2), round(toks)])
            print(f"   {cname}  {name:<12}  {fname}  {w:7.1f}  {left:8.1f}  {toks:13,.0f}"
                  f"  {toks / 4096:9.1f}")
J["cap"] = cap

# ---------- 4) 时间下限 ----------
print("\n4) Llama-3-8B（BF16），每个请求 4096 个词元，解码一步至少要多久：")
print("   （权重 + 这一批的 KV 缓存）÷ 带宽")
print("   显卡                  批大小   要读的 GB   每步 ms   每秒词元（整批）")
name, n, L, H, kvh, d = MODELS[4]
low = []
for (cname, cg, bw), Bs in zip(CARDS, [(1, 4, 8), (1, 8, 32, 96)]):
    for B in Bs:
        byt = n * 2 + B * 4096 * kv_per_token(L, kvh, d)
        ms = byt / (bw * GB) * 1000
        low.append([cname, bw, B, round(byt / GB, 2), round(ms, 2)])
        print(f"   {cname}，{bw} GB/s  {B:6d}  {byt / GB:10.1f}  {ms:8.1f}"
              f"  {B / ms * 1000:12,.0f}")
J["low"] = low

if "--json" in sys.argv:
    with open(sys.argv[sys.argv.index("--json") + 1], "w", encoding="utf-8") as f:
        json.dump({"llm_memory": J}, f, ensure_ascii=False)
