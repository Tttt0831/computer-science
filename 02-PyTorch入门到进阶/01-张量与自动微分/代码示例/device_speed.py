"""第 2 章：同一个矩阵乘法在 CPU 和 GPU 上各要多久。没有 GPU 时只测 CPU。"""
import time
import torch

def bench(device, n=2048, repeat=10):
    a = torch.randn(n, n, device=device)
    b = torch.randn(n, n, device=device)
    a @ b                                   # 预热：第一次调用有额外开销
    if device == "cuda":
        torch.cuda.synchronize()            # GPU 是异步的，计时前后都要等它算完
    t0 = time.perf_counter()
    for _ in range(repeat):
        c = a @ b
    if device == "cuda":
        torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / repeat
    flops = 2 * n ** 3                      # 一次 n×n 矩阵乘法约 2n³ 次浮点运算
    return dt, flops / dt / 1e12

torch.manual_seed(0)
dt, tf = bench("cpu")
print(f"CPU : {dt * 1000:7.1f} ms / 次，约 {tf:.2f} TFLOPS")
if torch.cuda.is_available():
    print("GPU :", torch.cuda.get_device_name(0))
    dt, tf = bench("cuda")
    print(f"CUDA: {dt * 1000:7.1f} ms / 次，约 {tf:.2f} TFLOPS")
    # 数据搬运也要时间：把一个 2048×2048 的 float32 张量（16 MB）从 CPU 拷到 GPU
    x = torch.randn(2048, 2048)
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(10):
        x.to("cuda")
    torch.cuda.synchronize()
    print(f"拷贝 16 MB 到 GPU：{(time.perf_counter() - t0) / 10 * 1000:.1f} ms")
else:
    print("没有检测到 CUDA，跳过 GPU 测试")
