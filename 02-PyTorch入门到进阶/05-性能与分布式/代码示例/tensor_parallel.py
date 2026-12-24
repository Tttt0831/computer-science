"""阶段 05 第 3 章：张量并行和流水线并行。
1) 用 2 个进程（gloo 后端、CPU）切开一个 MLP：第一个线性层按列切，第二个按行切。
   每个进程只存一半权重、只算一半，最后一次 All-Reduce 把两份部分结果加起来，等于完整的 MLP；
   反过来切（第一层按行切）不行：GELU 不能作用在部分和上；
2) 流水线并行的“气泡”：p 个阶段、m 个微批次时，空闲时间占 (p - 1) / (m + p - 1)。
python tensor_parallel.py"""
import os
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

WORLD, B, T, E = 2, 4, 8, 16


def weights():
    g = torch.Generator().manual_seed(0)
    W1 = torch.randn(E, 4 * E, generator=g) / E ** 0.5
    W2 = torch.randn(4 * E, E, generator=g) / (4 * E) ** 0.5
    x = torch.randn(B, T, E, generator=g)
    return W1, W2, x


def worker(rank, store, q):
    dist.init_process_group("gloo", init_method="file:///" + store.replace("\\", "/"), rank=rank, world_size=WORLD)
    W1, W2, x = weights()                                  # 为了演示方便先生成完整权重，再只留自己那一半
    h = 4 * E // WORLD
    W1_mine = W1[:, rank * h:(rank + 1) * h]               # 按列切：E × 2E
    W2_mine = W2[rank * h:(rank + 1) * h, :]               # 按行切：2E × E
    y_part = F.gelu(x @ W1_mine) @ W2_mine                 # 各算各的，中间不用通信
    y = y_part.clone()
    dist.all_reduce(y)                                     # 唯一的一次通信：把两份部分结果加起来
    q.put((rank, W1_mine.numel() + W2_mine.numel(), y_part.tolist(), y.tolist()))
    dist.destroy_process_group()


if __name__ == "__main__":
    store = os.path.join(tempfile.mkdtemp(), "store")
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=worker, args=(r, store, q)) for r in range(WORLD)]
    for pr in procs:
        pr.start()
    out = sorted(q.get() for _ in range(WORLD))
    for pr in procs:
        pr.join()
    W1, W2, x = weights()
    full = F.gelu(x @ W1) @ W2                             # 对照：一个进程算完整的 MLP
    print(f"1) MLP {E} → {4 * E} → {E}，输入 {B}×{T}×{E}，完整的权重有 {W1.numel() + W2.numel():,} 个数")
    for rank, n, part, y in out:
        part, y = torch.tensor(part), torch.tensor(y)
        print(f"   {rank} 号进程只存 {n:,} 个权重；它自己算出的部分结果和完整结果差 {(part - full).abs().max():.2f}，")
        print(f"   All-Reduce 之后和完整结果差 {(y - full).abs().max():.1e}")
    print(f"   每次前向只通信一次，大小等于这一层的输出 {B}×{T}×{E} = {B * T * E} 个数")
    a = x[..., :E // 2] @ W1[:E // 2]                      # 反过来：第一层按行切，每人得到的是部分和
    b = x[..., E // 2:] @ W1[E // 2:]
    print(f"   反过来切（第一层按行切）：a + b 和完整的 x @ W1 差 {(a + b - x @ W1).abs().max():.1e}，")
    print(f"   但 GELU(a) + GELU(b) 和 GELU(a + b) 差 {(F.gelu(a) + F.gelu(b) - F.gelu(a + b)).abs().max():.2f}，"
          "必须先通信再算 GELU")

    # 2) 流水线的气泡：GPipe 的调度，前向和反向各占 m + p - 1 个时间格，每个阶段只忙 m 格
    ms = [1, 2, 4, 8, 16, 32]
    print("\n2) 流水线并行的空闲比例 (p - 1) / (m + p - 1)，p 个阶段、m 个微批次：")
    print(("   阶段数 p   " + "".join(f"m = {m:<5}" for m in ms)).rstrip())
    for p in [2, 4, 8]:
        print((f"   {p:>6}     " + "".join(f"{(p - 1) / (m + p - 1):<9.1%}" for m in ms)).rstrip())
