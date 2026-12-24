"""阶段 05 第 3 章：在一台机器上用 2 个进程跑 DDP（gloo 后端、CPU，不需要多张 GPU）。
1) 每个进程拿一半数据，DDP 训练 3 步后，参数和单进程用整个批次训练完全一致；
2) DistributedSampler 怎样给每个进程分数据；
3) no_sync()：梯度累积时只在最后一个小批次通信；
4) ZeroRedundancyOptimizer（ZeRO-1）：每个进程只存一半的 Adam 状态，结果不变。
python ddp_demo.py
换成多张 GPU 时，只要把后端改成 nccl、模型和数据放到各自的 GPU 上，再用 torchrun 启动。"""
import os
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.distributed.algorithms.ddp_comm_hooks import default_hooks
from torch.distributed.optim import ZeroRedundancyOptimizer
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DistributedSampler, TensorDataset

WORLD, B, STEPS = 2, 16, 3


def make_model():
    torch.manual_seed(0)                                   # 每个进程用同样的种子：初始参数相同（DDP 也会从 0 号广播一次）
    return nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 1))


def data():
    g = torch.Generator().manual_seed(1)
    X = torch.randn(STEPS * B, 32, generator=g)
    return X, X[:, :1] * 2 - X[:, 1:2] + 0.1 * torch.randn(STEPS * B, 1, generator=g)


def flat(m):
    return torch.cat([p.detach().flatten() for p in m.parameters()])


def single():
    """对照：一个进程，每步用整个批次（16 个样本）。"""
    m = make_model()
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    X, Y = data()
    for s in range(STEPS):
        loss = nn.functional.mse_loss(m(X[s * B:(s + 1) * B]), Y[s * B:(s + 1) * B])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return flat(m)


def worker(rank, store, q):
    dist.init_process_group("gloo", init_method="file:///" + store.replace("\\", "/"), rank=rank, world_size=WORLD)
    X, Y = data()
    # 1) DDP：每个进程拿每个批次的一半，反向时 DDP 自动把梯度 All-Reduce 成平均值
    model = DDP(make_model())
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    half = B // WORLD
    for s in range(STEPS):
        lo = s * B + rank * half
        loss = nn.functional.mse_loss(model(X[lo:lo + half]), Y[lo:lo + half])
        opt.zero_grad()
        loss.backward()                                    # 这里发生 All-Reduce
        opt.step()
    p = flat(model.module)
    # 2) DistributedSampler：不打乱时，0 号拿 0, 2, 4, …，1 号拿 1, 3, 5, …
    idx = list(DistributedSampler(TensorDataset(X), num_replicas=WORLD, rank=rank, shuffle=False))[:6]
    # 3) no_sync：前 K-1 个小批次只在本地累加梯度，最后一个才通信
    calls = {"n": 0}
    def count_hook(state, bucket):                         # 数一数 DDP 真正发起了几次 All-Reduce
        calls["n"] += 1
        return default_hooks.allreduce_hook(state, bucket)
    m2 = DDP(make_model())
    m2.register_comm_hook(dist.group.WORLD, count_hook)
    K = 4
    for k in range(K):
        xb, yb = X[k * 4:(k + 1) * 4], Y[k * 4:(k + 1) * 4]
        if k < K - 1:
            with m2.no_sync():
                (nn.functional.mse_loss(m2(xb), yb) / K).backward()
        else:
            (nn.functional.mse_loss(m2(xb), yb) / K).backward()
    # 4) ZeRO-1：Adam 的状态按参数分给两个进程
    res = {}
    for name, zero in [("Adam", False), ("ZeRO-1", True)]:
        m3 = DDP(make_model())
        opt3 = (ZeroRedundancyOptimizer(m3.parameters(), optimizer_class=torch.optim.Adam, lr=0.01) if zero
                else torch.optim.Adam(m3.parameters(), lr=0.01))
        for s in range(STEPS):
            lo = s * B + rank * half
            l3 = nn.functional.mse_loss(m3(X[lo:lo + half]), Y[lo:lo + half])
            opt3.zero_grad()
            l3.backward()
            opt3.step()
        o = opt3.optim if zero else opt3
        state = sum(t.numel() for st in o.state.values() for t in st.values() if torch.is_tensor(t) and t.dim() > 0)
        res[name] = (state, flat(m3.module))
    q.put((rank, p.tolist(), idx, calls["n"], {k: v[0] for k, v in res.items()}, (res["Adam"][1] - res["ZeRO-1"][1]).abs().max().item()))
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
    ref = single()
    n = ref.numel()
    print(f"1) 模型 {n:,} 个参数，每步 {B} 个样本；DDP 用 {WORLD} 个进程，每个进程每步 {B // WORLD} 个")
    for rank, p, *_ in out:
        p = torch.tensor(p)
        print(f"   {rank} 号进程训练 {STEPS} 步后，和单进程整批训练的参数最大差 {(p - ref).abs().max().item():.1e}")
    print("\n2) DistributedSampler（不打乱）分到的前 6 个样本：")
    for rank, _, idx, *_ in out:
        print(f"   {rank} 号进程：{idx}")
    print(f"\n3) 4 个小批次的梯度累积，前 3 个包在 no_sync() 里：DDP 只发起了 {out[0][3]} 次 All-Reduce")
    st = out[0][4]
    print(f"\n4) 每个进程存的 Adam 状态：普通 Adam {st['Adam']:,} 个数")
    print(f"   ZeRO-1：0 号进程 {st['ZeRO-1']:,} 个数，1 号进程 {out[1][4]['ZeRO-1']:,} 个数")
    print(f"   两种做法训练 {STEPS} 步后的参数最大差 {out[0][5]:.1e}")
