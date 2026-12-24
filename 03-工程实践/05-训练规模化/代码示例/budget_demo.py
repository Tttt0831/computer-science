"""第 1 章第 6 节：训练一个模型要多少 GPU 小时。训练的计算量 C ≈ 6·N·D。
1) 用 Llama 2 论文公布的 GPU 小时检验公式：反推出的 MFU 应该在常见的 30%–50%
2) 按同样的公式估算几个例子"""
import json
import sys

A100 = 312e12                     # A100 的 BF16 稠密峰值（每秒浮点运算）
H100 = 989e12                     # H100 SXM 的 BF16 稠密峰值
LLAMA2 = [("7B", 7e9, 184_320), ("13B", 13e9, 368_640), ("34B", 34e9, 1_038_336),
          ("70B", 70e9, 1_720_320)]               # 都训练了 2 万亿个词元，A100-80GB


def gpu_hours(N, D, peak, mfu):
    return 6 * N * D / (peak * mfu) / 3600


def main():
    out = {}
    print("1) Llama 2：2 万亿个词元，论文公布的 A100 GPU 小时，反推 MFU")
    rows = []
    for name, N, h in LLAMA2:
        C = 6 * N * 2e12
        mfu = C / (h * 3600 * A100)
        rows.append([name, N, h, C, mfu])
        print(f"   {name:>4}  C = {C:.2e} 次运算   {h:>9,} GPU 小时"
              f"   反推 MFU {mfu:.0%}")
    out["llama2"] = rows

    print("\n2) 几个例子（MFU 按 40% 算）")
    ex = []
    cases = [("1B 参数 × 200 亿词元", 1e9, 20e9, A100, 8),
             ("7B 参数 × 2 万亿词元", 7e9, 2e12, A100, 1024),
             ("7B 参数 × 2 万亿词元", 7e9, 2e12, H100, 1024),
             ("70B 参数 × 15 万亿词元", 70e9, 15e12, H100, 16384)]
    for name, N, D, peak, gpus in cases:
        h = gpu_hours(N, D, peak, 0.4)
        card = "A100" if peak == A100 else "H100"
        ex.append([name, N, D, card, gpus, h])
        print(f"   {name:<20} {card} {h:>10,.0f} GPU 小时"
              f"  {gpus:>5} 张卡要 {h / gpus / 24:5.1f} 天")
    out["examples"] = ex
    if len(sys.argv) > 1:
        json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False)


if __name__ == "__main__":
    main()
