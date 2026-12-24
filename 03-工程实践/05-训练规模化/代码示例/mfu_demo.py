"""第 1 章第 5 节：算力利用率 MFU = 实际每秒完成的模型运算 / 硬件的峰值。
1) 这台机器的“峰值”：大矩阵乘法每秒能做多少次浮点运算（4 个线程，float32）
2) 训练第 3 章的字节级小 GPT：每个词元要 6N + 6EV + 12LTE 次运算
   （参数、输出层、注意力），乘上每秒处理的词元数，就是实际完成的运算
3) 模型越宽、批量越大，利用率越高：小矩阵喂不饱计算单元
在空闲的机器上运行，计时才准。"""
import json
import sys
import time

import numpy as np
import torch

import tinylm

torch.set_num_threads(4)


def peak():
    best = []
    for n in [512, 1024, 2048, 3072]:
        a, b = torch.randn(n, n), torch.randn(n, n)
        a @ b
        reps = max(3, int(2e10 / (2 * n ** 3)))
        t = time.time()
        for _ in range(reps):
            a @ b
        best.append((n, 2 * n ** 3 * reps / (time.time() - t)))
    return best


def flops_per_token(E, L, V=tinylm.V, T=tinylm.T):
    return 6 * tinylm.n_params(E, L) + 6 * E * V + 12 * L * T * E


def throughput(E, L, batch, secs=3.0):
    torch.manual_seed(0)
    model = tinylm.GPT(E, L)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randint(0, 256, (batch, tinylm.T))
    y = torch.randint(0, 256, (batch, tinylm.T))

    def one():
        loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    for _ in range(3):
        one()
    n, t = 0, time.time()
    while time.time() - t < secs:
        one()
        n += 1
    return n * batch * tinylm.T / (time.time() - t)


def main():
    out = {}
    print("1) 矩阵乘法的速度（float32，4 个线程）")
    pk = peak()
    for n, f in pk:
        print(f"   {n}×{n}：{f / 1e9:6.1f} GFLOP/s")
    P = max(f for _, f in pk)
    print(f"   取最快的 {P / 1e9:.1f} GFLOP/s 当作这台机器的峰值")
    out["peak"] = pk

    print("\n2) 训练小 GPT（3 层，上下文 64 字节）的利用率")
    print("   宽度   参数量    批量   每秒词元    实际 GFLOP/s    MFU")
    rows = []
    for E in [32, 64, 128, 256, 512]:
        for batch in [4, 16, 64]:
            tps = throughput(E, 3, batch)
            f = tps * flops_per_token(E, 3)
            rows.append([E, tinylm.n_params(E, 3), batch, tps, f, f / P])
            print(f"   {E:>4} {tinylm.n_params(E, 3):>10,} {batch:>5} {tps:>10,.0f}"
                  f"   {f / 1e9:10.1f}     {f / P:6.1%}")
    out["rows"] = rows
    print("\n3) 每个词元的运算里，6N 占多少（其余是输出层和注意力）")
    shapes = [("宽度 32、3 层", 32, 3, 256, 64),
              ("宽度 128、3 层", 128, 3, 256, 64),
              ("宽度 512、3 层", 512, 3, 256, 64),
              ("Llama 2 7B 的形状", 4096, 32, 32000, 4096)]
    for name, E, L, V, T in shapes:
        six = 6 * tinylm.n_params(E, L)
        print(f"   {name:<18}6N 占 {six / flops_per_token(E, L, V, T):.0%}")
    best = max(rows, key=lambda r: r[5])
    print(f"\n   最高 {best[5]:.0%}（宽度 {best[0]}、批量 {best[2]}）；"
          f"最低 {min(r[5] for r in rows):.1%}")
    if len(sys.argv) > 1:
        json.dump(out, open(sys.argv[1], "w", encoding="utf-8"))


if __name__ == "__main__":
    main()
