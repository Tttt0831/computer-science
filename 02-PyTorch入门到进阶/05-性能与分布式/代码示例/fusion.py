"""阶段 05 第 2 章：算子融合。
1) 同一个 GELU，拆成 8 个小运算、用一个现成的核函数、以及把“加偏置 + GELU”融合成一个自己写的核函数；
   逐元素运算受带宽限制，用时 ≈ 读写显存的字节数 ÷ 显存带宽；
2) torch.compile 的第一步：TorchDynamo 把 Python 代码捕获成计算图，遇到 .item() 这类操作会断开；
3) 本机能不能用 torch.compile 的默认后端生成 GPU 代码。
python fusion.py                   # 打印结果
python fusion.py --json data.json  # 同时把网页可视化用的数据存进文件"""
import json
import sys
import warnings
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile

from common import dev, gpu_time, load_data, make_model

JSON = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
warnings.filterwarnings("ignore")
N = 16 * 2 ** 20
x = torch.randn(N, device=dev, dtype=torch.float16)
bias = torch.randn(N, device=dev, dtype=torch.float16)


def gelu_by_hand(x):                       # 8 个运算，每个都是一个单独的核函数
    return 0.5 * x * (1 + torch.tanh(0.7978845608 * (x + 0.044715 * x ** 3)))


fused_bias_gelu = torch.cuda.jiterator._create_jit_fn(   # 运行时编译一个核函数
    "template <typename T> T f(T x, T b) {"
    "  float y = float(x) + float(b);"                     # 每个线程处理一个元素
    "  float u = 0.7978845608f * (y + 0.044715f * y * y * y);"
    "  return T(0.5f * y * (1.0f + tanhf(u)));"            # 只写回最终结果
    "}")


def kernels(fn):
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        fn()
        torch.cuda.synchronize()
    return sum(1 for e in p.events() if e.device_type.name == "CUDA")


# 第三项：一共读写几次“一个张量”（32 MB）。手写版 8 个运算里 6 个读 1 写 1、2 个读 2 写 1
CASES = [
    ("手写 GELU（8 个小运算）", lambda: gelu_by_hand(x), 6 * 2 + 2 * 3),
    ("F.gelu（一个核函数）", lambda: F.gelu(x, approximate="tanh"), 2),
    ("加偏置 + F.gelu", lambda: F.gelu(x + bias, approximate="tanh"), 3 + 2),
    ("加偏置 + GELU 融合成一个", lambda: fused_bias_gelu(x, bias), 3),
]
ref = F.gelu(x + bias, approximate="tanh").float()
err = (fused_bias_gelu(x, bias).float() - ref).abs().max().item()
big = torch.empty(128 * 2 ** 20, device=dev, dtype=torch.float16)
big2 = torch.empty_like(big)
BW = 2 * big.numel() * 2 / gpu_time(lambda: big2.copy_(big), n=20) / 1e6   # 拷贝 256 MB，读 + 写，GB/s
del big, big2
MBT = N * 2 // 2 ** 20                                     # 一个张量的 MB 数
print(f"1) {N // 2 ** 20}M 个 FP16 元素（每个张量 {MBT} MB），实测显存带宽 {BW:.1f} GB/s：")
print("   写法                       核函数    读写显存   按带宽估算     实测")
rows = []
for name, fn, nt in CASES:
    t = gpu_time(fn, n=50) * 1000
    k = kernels(fn)
    mb = nt * MBT
    est = mb * 2 ** 20 / (BW * 1e3)                        # 字节 ÷ (字节/微秒)
    rows.append([name, k, mb, round(est), round(t)])
    w = 28 - sum(2 if ord(c) > 127 else 1 for c in name)
    print(f"   {name}{' ' * w}{k:4d}    {mb:5d} MB    {est:6.0f} μs   {t:6.0f} μs")
print(f"   融合核函数和 PyTorch 结果的最大差 {err:.4f}（FP16 的舍入）")

# 2) TorchDynamo 捕获计算图
chars, train, _ = load_data()
model = make_model(len(chars)).eval()
idx = train[:256][None].to(dev)
ex = torch._dynamo.explain(model)(idx)
print(f"\n2) TorchDynamo 捕获 GPT 的前向：{ex.graph_count} 张图，{ex.op_count} 个运算，断开 {ex.graph_break_count} 次")


def with_item(x):
    y = F.gelu(x) * 2
    if y.mean().item() > 0:                                # 需要一个 Python 数：图在这里断开
        y = y + 1
    return y.relu()


torch._dynamo.reset()
ex2 = torch._dynamo.explain(with_item)(torch.randn(8, device=dev))
print(f"   含 .item() 的函数：{ex2.graph_count} 张图，断开 {ex2.graph_break_count} 次，原因：{ex2.break_reasons[0].reason}")

# 3) 默认后端（Inductor）需要 Triton 才能为 GPU 生成核函数
torch._dynamo.reset()
try:
    torch.compile(gelu_by_hand)(x)
    print("\n3) torch.compile 成功")
    ok = True
except Exception as e:                                     # noqa: BLE001
    print(f"\n3) torch.compile 失败：{type(e).__name__}")
    print(f"   {str(e).split('.')[0]}.")
    ok = False
if JSON:                                                   # 网页可视化用的数据
    Path(JSON).write_text(json.dumps({"bw": round(BW, 1), "rows": rows, "compile": ok}, ensure_ascii=False), encoding="utf-8")
