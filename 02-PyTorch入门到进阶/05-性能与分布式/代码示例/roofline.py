"""阶段 05 第 2 章：屋顶线模型。先测出这块 GPU 的峰值带宽和峰值算力，
再测一组运算（都用 FP16），看它们落在“带宽受限”还是“算力受限”的区域。
python roofline.py                   # 打印结果
python roofline.py --json data.json  # 同时把网页可视化用的数据存进文件"""
import json
import math
import sys
import unicodedata
from pathlib import Path

import torch
import torch.nn.functional as F

from common import gpu_time

JSON = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
h = torch.float16
r = lambda *s: torch.randn(*s, device="cuda", dtype=h)

# 1) 两个峰值
x, y = r(128 * 2 ** 20), r(128 * 2 ** 20)                  # 各 256 MB
t = gpu_time(lambda: y.copy_(x), n=20)
BW = 2 * x.numel() * 2 / t / 1e6                          # 读 + 写，GB/s
a, b = r(4096, 4096), r(4096, 4096)
t = gpu_time(lambda: a @ b, n=20)
PEAK = 2 * 4096 ** 3 / t / 1e9                            # TFLOP/s
RIDGE = PEAK * 1e12 / (BW * 1e9)
print(f"1) 峰值带宽 {BW:.1f} GB/s（拷贝 256 MB），峰值算力 {PEAK:.2f} TFLOP/s（FP16 4096 矩阵乘法）")
print(f"   拐点：算术强度 {RIDGE:.0f} FLOP/字节。低于它受带宽限制，高于它受算力限制")
del x, y


# 2) 一组运算：(名字, 函数, 浮点运算次数, 最少要读写的字节数)
def mm(m, k, n):
    A, Bm = r(m, k), r(k, n)
    return lambda: A @ Bm, 2 * m * k * n, (m * k + k * n + m * n) * 2


N = 32 * 2 ** 20
u, v, w = r(N), r(N), r(N)
q = r(16, 6, 256, 64)
OPS = [
    ("逐元素加法 x + y", lambda: u + v, N, 3 * N * 2),
    ("乘加 x * y + z", lambda: torch.addcmul(w, u, v), 2 * N, 4 * N * 2),
    ("矩阵 × 向量 1×4096 · 4096×4096", *mm(1, 4096, 4096)),
    ("16×4096 · 4096×4096", *mm(16, 4096, 4096)),
    ("128×4096 · 4096×4096", *mm(128, 4096, 4096)),
    ("GPT 的 MLP 层 4096×384 · 384×1536", *mm(4096, 384, 1536)),
    ("注意力 B16 H6 T256 d64（因果）", lambda: F.scaled_dot_product_attention(q, q, q, is_causal=True),
     4 * 16 * 6 * 256 * 256 * 64 // 2, 4 * q.numel() * 2),
    ("方阵 1024", *mm(1024, 1024, 1024)),
    ("方阵 4096", *mm(4096, 4096, 4096)),
]

def sig3(v):                                               # 保留 3 位有效数字：0.0262、2.07、9.22
    return f"{v:.{max(0, 2 - math.floor(math.log10(v)))}f}"


print("\n2) 运算" + " " * 35 + "强度    用时 μs  TFLOP/s    屋顶  占屋顶")   # 强度的单位是 FLOP/字节
pts = []
for name, fn, flop, byte in OPS:
    t = gpu_time(fn, n=50)
    ai = flop / byte
    perf = flop / t / 1e9
    roof = min(PEAK, ai * BW / 1000)                       # 这个强度下最多能达到的速度
    pts.append([name, round(ai, 2), round(t * 1000, 1), float(sig3(perf)), float(sig3(roof)), round(perf / roof * 100)])
    w_ = 34 - sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in name)   # 汉字占两格
    print(f"   {name}{' ' * w_}{ai:9.2f}  {t * 1000:9.1f}  {sig3(perf):>7}  {sig3(roof):>6}   {perf / roof:5.0%}")
if JSON:                                                   # 网页可视化用的数据
    Path(JSON).write_text(json.dumps({"bw": round(BW, 1), "peak": round(PEAK, 2), "pts": pts}, ensure_ascii=False), encoding="utf-8")
