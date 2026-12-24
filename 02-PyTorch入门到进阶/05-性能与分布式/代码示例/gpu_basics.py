"""阶段 05 第 1 章：GPU 为什么快、数据怎样搬过去、为什么计时要同步。
python gpu_basics.py                   # 打印结果
python gpu_basics.py --json data.json  # 同时把网页可视化用的数据存进文件"""
import json
import sys
import time
from pathlib import Path

import torch

from common import MB, gpu_time

assert torch.cuda.is_available(), "这个脚本需要一块 NVIDIA GPU"
JSON = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
out = {}
p = torch.cuda.get_device_properties(0)
print(f"1) 设备：{p.name}，计算能力 {p.major}.{p.minor}")
print(f"   {p.multi_processor_count} 个 SM，显存 {p.total_memory / 2**30:.1f} GiB；CPU 线程 {torch.get_num_threads()}")


def cpu_time(fn, n):
    fn()
    t = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t) / n * 1000


# 1) 矩阵乘法：CPU 和 GPU（都用 FP32），每秒能做多少次浮点运算
torch.backends.cuda.matmul.allow_tf32 = False             # 先用真正的 FP32，第 5 节再讲 TF32
rows = []
for N in [64, 128, 256, 512, 1024, 2048, 4096]:
    a, b = torch.randn(N, N), torch.randn(N, N)
    ga, gb = a.cuda(), b.cuda()
    tc = cpu_time(lambda: a @ b, n=max(2, 2000 // N))
    tg = gpu_time(lambda: ga @ gb, n=max(10, 20000 // N))
    flop = 2 * N ** 3
    rows.append([N, tc, tg, flop / tc / 1e9, flop / tg / 1e9])   # flop / 毫秒 / 1e9 = TFLOP/s
    if N == 64:
        print("   N×N 矩阵乘法    CPU 毫秒   GPU 毫秒   CPU TFLOP/s  GPU TFLOP/s  GPU 快几倍")
    print(f"   {N:>5}          {tc:9.3f}  {tg:9.3f}   {flop / tc / 1e9:9.3f}   {flop / tg / 1e9:9.3f}   {tc / tg:8.1f}")
out["matmul"] = [[N, round(tc, 3), round(tg, 3), round(fc, 3), round(fg, 3)] for N, tc, tg, fc, fg in rows]   # 和打印的位数相同

# 2) 搬数据：CPU 内存 → 显存，普通内存和锁页内存（pinned）
x = torch.randn(64 * MB)                                   # 64M 个 float32 = 256 MB
xp = x.pin_memory()
gx = torch.empty_like(x, device="cuda")
t_page = gpu_time(lambda: gx.copy_(x), n=5)
t_pin = gpu_time(lambda: gx.copy_(xp, non_blocking=True), n=5)
t_back = gpu_time(lambda: x.copy_(gx), n=5)
t_inside = gpu_time(lambda: gx.mul_(1.0), n=20)            # 在显存内部读一遍、写一遍
size = x.numel() * 4 / 2**30
out["copy"] = [[round(t, 1), round(gb / t * 1000, 1)] for t, gb in [(t_page, size), (t_pin, size), (t_back, size), (t_inside, 2 * size)]]
print(f"\n2) 搬运 {x.numel() * 4 // MB} MB：")
print(f"   CPU→GPU 普通内存  {t_page:6.1f} ms  {size / t_page * 1000:5.1f} GB/s")
print(f"   CPU→GPU 锁页内存  {t_pin:6.1f} ms  {size / t_pin * 1000:5.1f} GB/s")
print(f"   GPU→CPU          {t_back:6.1f} ms  {size / t_back * 1000:5.1f} GB/s")
print(f"   显存里读写一遍    {t_inside:6.1f} ms  {2 * size / t_inside * 1000:5.1f} GB/s（读 + 写）")
del x, xp, gx

# 3) 异步：Python 发出命令就返回，GPU 在后面排队执行
a = torch.randn(4096, 4096, device="cuda")
torch.cuda.synchronize()
t = time.perf_counter()
for _ in range(10):
    c = a @ a
t_launch = (time.perf_counter() - t) * 1000                # 只是把 10 个命令放进队列
torch.cuda.synchronize()
t_all = (time.perf_counter() - t) * 1000                   # 等队列真正做完
t = time.perf_counter()
for _ in range(10):
    c = a @ a
s = c.sum().item()                                         # .item() 要把结果拿回 CPU，会悄悄等 GPU 做完
t_item = (time.perf_counter() - t) * 1000
ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
ev0.record()
for _ in range(10):
    c = a @ a
ev1.record()
torch.cuda.synchronize()
t_event = ev0.elapsed_time(ev1)
out["async"] = [round(t_launch, 2), round(t_all, 2), round(t_item, 2), round(t_event, 2)]
print("\n3) 10 次 4096×4096 矩阵乘法：")
print(f"   不同步就停表         {t_launch:7.2f} ms   ← 只是发出了命令")
print(f"   synchronize 后停表   {t_all:7.2f} ms")
print(f"   最后调用 .item()     {t_item:7.2f} ms   ← .item() 隐含了同步")
print(f"   CUDA 事件计时        {t_event:7.2f} ms")

# 4) 很小的运算：每次启动一个 GPU 核函数都有固定开销
small = []
for n in [1_000, 100_000, 10_000_000]:
    xc, xg = torch.zeros(n), torch.zeros(n, device="cuda")
    tc = cpu_time(lambda: xc.add_(1), n=200 if n < 10**7 else 20)
    tg = gpu_time(lambda: xg.add_(1), n=200)
    small.append([n, round(tc * 1000, 1), round(tg * 1000, 1)])
out["small"] = small
print("\n4) 一次加法 x += 1 用时（微秒）：")
for n, tc, tg in small:
    print(f"   {n:>10,} 个元素   CPU {tc:8.1f}   GPU {tg:8.1f}")

if JSON:                                                   # 网页可视化用的数据
    Path(JSON).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
