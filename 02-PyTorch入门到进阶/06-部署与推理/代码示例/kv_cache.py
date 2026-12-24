"""阶段 06 第 3 章：自回归生成与 KV 缓存。
1) 阶段 04 的小 GPT 一步一步生成：每一步的输入有多长，下一个字的概率；
2) 生成 n 个词元，不用缓存和用缓存各要处理多少个位置；
3) 小 GPT 贪心生成 100 个字：不用缓存和用缓存，生成的文字是否一样；缓存有多大；
4) 和 GPT-2 small 一样大小的模型（BF16）：生成第 n 个词元要多久，生成 500 个词元一共要多久。
加 --json FILE 把画图用的数据存下来。"""
import json
import sys
import time

import torch

from common import dev, get_gpt, gpu_time
from llm_infer import KVCache, forward_cached, generate_cached, generate_nocache, gpt2_small

torch.backends.cuda.matmul.allow_tf32 = False      # 用严格的 FP32，方便比较两种做法的结果
model, chars, stoi, _ = get_gpt()
enc = lambda s: torch.tensor([[stoi[c] for c in s]], device=dev)
dec = lambda ids: "".join(chars[i] for i in ids).replace("\n", "⏎")
J = {}

# ---------- 1) 一步一步生成 ----------
prompt = "虚拟内存"
print(f"1) 小 GPT 从“{prompt}”开始，每一步把目前的整个序列送进模型，取最后一个位置的预测：")
idx, steps = enc(prompt), []
with torch.no_grad():
    for s in range(8):
        p = model(idx)[0][0, -1].softmax(-1)
        top = p.topk(3)
        nxt = top.indices[0].item()
        cand = [(dec([i]), round(v, 3)) for v, i in zip(top.values.tolist(), top.indices.tolist())]
        steps.append({"inp": dec(idx[0].tolist()), "cand": cand})
        print(f"   第 {s + 1} 步  输入 {idx.shape[1]:2d} 个字  "
              + "  ".join(f"{c}:{v:.3f}" for c, v in cand) + f"  → 取“{dec([nxt])}”")
        idx = torch.cat([idx, torch.tensor([[nxt]], device=dev)], dim=1)
print(f"   结果：{dec(idx[0].tolist())}")
J["steps"] = steps

# ---------- 2) 要处理多少个位置 ----------
print("\n2) 提示长 P，生成 n 个词元，要送进模型的位置一共有多少个：")
print("      P      n     不用缓存      用缓存      倍数")
rows = []
for P, n in [(4, 100), (24, 500), (1000, 1000), (1000, 4000)]:
    no = sum(P + i for i in range(n))               # 第 i 步要算 P+i 个位置
    yes = P + n - 1                                  # 预填充 P 个，之后每步 1 个
    rows.append([P, n, no, yes])
    print(f"   {P:4d}  {n:5d}  {no:11,d}  {yes:10,d}  {no / yes:7.0f}")
J["count"] = rows

# ---------- 3) 结果一样吗 ----------
n = 100
cache = KVCache(model, 1)
scratch = KVCache(model, 1)
a = generate_nocache(model, enc(prompt), n, scratch)
b = generate_cached(model, enc(prompt), n, cache)
with torch.no_grad():                                # 同一个位置，两种算法给出的打分差多少
    full = forward_cached(model, b, scratch, 0)[0, -2]
    inc = forward_cached(model, b[:, -2:-1], cache, b.shape[1] - 2)[0, -1]
c = model.cfg
print(f"\n3) 小 GPT 贪心生成 {n} 个字：")
print(f"   不用缓存：{dec(a[0, :36].tolist())}……")
print(f"   用缓存：  {dec(b[0, :36].tolist())}……")
same = (a == b).all().item()
print(f"   {n} 个字完全一样：{same}；最后一步两种算法的打分最多差 {(full - inc).abs().max().item():.1e}")
print(f"   缓存的形状：{c['L']} 层 × k、v 两份 × (B=1, H={c['H']}, Tmax={c['T']}, "
      f"d={c['E'] // c['H']})，FP32 共 {cache.nbytes() / 1024:.0f} KB")
print(f"   每个词元占 2 × {c['L']} × {c['E']} × 4 字节 = {2 * c['L'] * c['E'] * 4 / 1024:.0f} KB")
J["same"] = same

# ---------- 4) 大一点的模型：时间 ----------
del model, cache, scratch
big = gpt2_small()
nparam = sum(p.numel() for p in big.parameters())
cache, scratch = KVCache(big, 1), KVCache(big, 1)
g = torch.Generator(device=dev).manual_seed(0)
x = torch.randint(50257, (1, 1024), device=dev, generator=g)
for _ in range(20):                                  # 预热，让 GPU 升到正常频率
    forward_cached(big, x[:, :512], scratch, 0)
print(f"\n4) 和 GPT-2 small 一样大小的模型（{nparam / 1e6:.1f}M 个参数，BF16，随机权重）\n"
      f"   生成第 n 个词元的用时：")
print("        n   不用缓存 ms   用缓存 ms   倍数")
curve = []
for n in [16, 128, 256, 384, 512, 640, 768, 896, 1023]:
    t_no = gpu_time(lambda: forward_cached(big, x[:, :n], scratch, 0, last_only=True), n=10)
    forward_cached(big, x[:, :n], cache, 0)          # 先把前 n 个位置的 k、v 填进缓存
    t_yes = gpu_time(lambda: forward_cached(big, x[:, n:n + 1], cache, n), n=50)
    curve.append([n, round(t_no, 3), round(t_yes, 3)])
    print(f"   {n:6d}   {t_no:10.2f}   {t_yes:9.2f}   {t_no / t_yes:5.1f}")
J["curve"] = curve

P, n = 24, 500
tot = {}
for name, fn in [("不用缓存", lambda: generate_nocache(big, x[:, :P], n, scratch)),
                 ("用缓存", lambda: generate_cached(big, x[:, :P], n, cache))]:
    fn()                                             # 预热
    torch.cuda.synchronize()
    t = time.perf_counter()
    fn()
    torch.cuda.synchronize()
    tot[name] = time.perf_counter() - t
print(f"   从 {P} 个词元的提示生成 {n} 个：不用缓存 {tot['不用缓存']:.2f} s，"
      f"用缓存 {tot['用缓存']:.2f} s，快 {tot['不用缓存'] / tot['用缓存']:.1f} 倍")
J["total"] = [P, n, round(tot["不用缓存"], 3), round(tot["用缓存"], 3)]

if "--json" in sys.argv:
    with open(sys.argv[sys.argv.index("--json") + 1], "w", encoding="utf-8") as f:
        json.dump({"kv_cache": J}, f, ensure_ascii=False)
