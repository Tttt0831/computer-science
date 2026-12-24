"""阶段 04 第 2 章：注意力的代价随序列长度怎样增长。
在 GPU 上比较两种实现的前向时间和峰值显存（batch 1、8 个头、每头 64 维、FP16）：
  手写：先算出完整的 T×T 打分矩阵，再 softmax，再乘 V；
  F.scaled_dot_product_attention：PyTorch 会挑选分块计算的内核，不保存完整的打分矩阵。"""
import math

import torch
import torch.nn.functional as F

assert torch.cuda.is_available(), "这个例子需要 GPU"
dev = "cuda"
B, H, D = 1, 8, 64


def manual(q, k, v):
    s = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])   # (B, H, T, T)
    return s.softmax(-1) @ v


def measure(fn, T, reps=10):
    q, k, v = (torch.randn(B, H, T, D, device=dev, dtype=torch.float16) for _ in range(3))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    try:
        fn(q, k, v)                                        # 预热一次，同时记录峰值显存
        torch.cuda.synchronize()
        peak = (torch.cuda.max_memory_allocated() - base) / 2**20
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(reps):
            fn(q, k, v)
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) / reps, peak
    except torch.OutOfMemoryError:
        return None, None
    finally:
        del q, k, v
        torch.cuda.empty_cache()


measure(manual, 256)                                       # 先跑一次，让 cuBLAS 等库分配好工作区
measure(F.scaled_dot_product_attention, 256)
print(torch.cuda.get_device_name(), f"  显存 {torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GB")
print(f"B={B}, H={H}, D={D}, FP16；时间是 10 次前向的平均，显存是除输入以外新增的峰值")
print(f"{'T':>6} | {'打分矩阵':>9} | {'手写 ms':>8} {'手写 MB':>8} | {'SDPA ms':>8} {'SDPA MB':>8}")
for T in [256, 512, 1024, 2048, 4096, 8192, 16384]:
    mat = B * H * T * T * 2 / 2**20                        # 一个 FP16 打分矩阵有多大
    t1, m1 = measure(manual, T)
    t2, m2 = measure(F.scaled_dot_product_attention, T)
    a = f"{t1:8.2f} {m1:8.1f}" if t1 is not None else f"{'显存不足':>14}"
    b = f"{t2:8.2f} {m2:8.1f}" if t2 is not None else f"{'显存不足':>14}"
    print(f"{T:6d} | {mat:7.0f}MB | {a} | {b}")
