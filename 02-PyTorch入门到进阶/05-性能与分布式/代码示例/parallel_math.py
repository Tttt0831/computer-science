"""阶段 05 第 3 章：分布式训练的几笔账（纯计算，不需要 GPU）。
1) 混合精度 + Adam：每个参数要存多少字节；
2) DDP 和 ZeRO-1/2/3（FSDP 的完全分片就是 ZeRO-3）：每张卡存多少模型状态、每步通信多少；
3) 7B 模型在 24 GB、80 GB 的卡上，至少要几张卡才放得下模型状态；
4) 同步一次梯度要多久。
只算模型状态（权重、梯度、优化器状态），不算激活值；1 GB 按 10^9 字节算。
python parallel_math.py"""
import unicodedata

PSI, N, GB = 7e9, 8, 1e9
KINDS = ["DDP", "ZeRO-1", "ZeRO-2", "ZeRO-3"]


def pad(t, w):                                             # 按显示宽度补空格：汉字占两格
    return t + " " * (w - sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in t))


def per_gpu(kind, psi, n):
    """每张卡存的模型状态（字节）：BF16 权重 2Ψ、BF16 梯度 2Ψ、FP32 主权重和 Adam 的 m、v 共 12Ψ。"""
    return {"DDP": 16 * psi,                               # 全都复制 n 份
            "ZeRO-1": 4 * psi + 12 * psi / n,              # 只把优化器状态分成 n 份
            "ZeRO-2": 2 * psi + 14 * psi / n,              # 再把梯度也分掉
            "ZeRO-3": 16 * psi / n}[kind]                  # 连权重也分掉


def comm(kind, psi, n):
    """每张卡每步发送的字节数（接收的一样多）。一次 All-Reduce = reduce-scatter + all-gather。"""
    unit = (n - 1) / n * 2 * psi                           # 一次 reduce-scatter 或 all-gather，BF16
    return {"DDP": 2, "ZeRO-1": 2, "ZeRO-2": 2, "ZeRO-3": 3}[kind] * unit


print("1) 混合精度 + Adam，每个参数 16 字节：BF16 权重 2、梯度 2，FP32 主权重 4、m 4、v 4")
print(f"\n2) {PSI / 1e9:.0f}B 参数，{N} 张卡，每张卡：")
print("   做法       模型状态     每步发送     分到 N 份的部分")
PART = {"DDP": "无", "ZeRO-1": "优化器状态", "ZeRO-2": "优化器状态、梯度", "ZeRO-3": "优化器状态、梯度、权重"}
for k in KINDS:
    print(f"   {k:<8} {per_gpu(k, PSI, N) / GB:8.2f} GB  {comm(k, PSI, N) / GB:8.2f} GB     {PART[k]}")

print(f"\n3) {PSI / 1e9:.0f}B 参数，只放模型状态，至少要几张卡：")
print("   做法       24 GB 的卡      80 GB 的卡")
for k in KINDS:
    need = []
    for cap in [24, 80]:
        n = next((n for n in range(1, 1025) if per_gpu(k, PSI, n) <= cap * GB), None)
        need.append(f"{n} 张" if n else "放不下")
    print(f"   {k:<8}   " + "".join(pad(s, 15) for s in need).rstrip())

print("\n4) 同步一次梯度（BF16，环形 All-Reduce）要多久，带宽按每个方向的理论值：")
print("   模型                 卡数  每张卡发送   PCIe 4.0（32 GB/s）  NVLink（300 GB/s）")
for name, psi, n in [("本阶段的 GPT 1135 万", 11_346_816, 4), ("7B 模型", PSI, N)]:
    b = comm("DDP", psi, n)
    print(f"   {pad(name, 20)} {n:>3}  {b / GB:7.3f} GB{b / 32e9 * 1000:20.1f} ms{b / 300e9 * 1000:17.1f} ms")
