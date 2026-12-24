"""第 2 章第 6 节：弹性训练。在一个进程里模拟数据并行的 W 个“工人”：
每个工人算自己那份数据的梯度，再按样本数加权平均（真实集群上这一步是 all-reduce）。
1) 全局批量相同时，工人数不影响梯度，只差浮点舍入
2) 训练到一半少了一个工人：这个 epoch 剩下的数据怎样重新分配，才能每个样本正好用一次
3) 少了一个工人以后的三种做法，各训练 1200 步比较"""
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_job import idx                                  # noqa: E402

torch.set_num_threads(4)


def net():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 10))


def grads(model, xs, ys, sizes):
    """sizes 是每个工人分到的样本数。每个工人各自算平均损失的梯度，
    再按样本数加权平均。"""
    acc = [torch.zeros_like(p) for p in model.parameters()]
    start = 0
    for n in sizes:
        model.zero_grad()
        F.cross_entropy(model(xs[start:start + n]), ys[start:start + n]).backward()
        for a, p in zip(acc, model.parameters()):
            a += p.grad * (n / sum(sizes))
        start += n
    return acc


def pad(s, w):
    return s + " " * (w - sum(2 if ord(c) > 127 else 1 for c in s))


def split(total, workers):
    """把 total 个样本平均分给 workers 个工人：128 分给 3 个是 43、43、42。"""
    return [total // workers + (i < total % workers) for i in range(workers)]


def train(x, y, xt, yt, plan, steps=1200):
    """plan(step) 返回这一步每个工人分到的样本数和学习率倍数。
    数据按一个固定的顺序依次取。"""
    model = net()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    perm = torch.randperm(len(x), generator=torch.Generator().manual_seed(1))
    pos, losses = 0, []
    for s in range(steps):
        sizes, mult = plan(s)
        g = sum(sizes)
        if pos + g > len(x):
            g2 = torch.Generator().manual_seed(2 + s)
            perm, pos = torch.randperm(len(x), generator=g2), 0
        b = perm[pos:pos + g]
        pos += g
        for gr, p in zip(grads(model, x[b], y[b], sizes), model.parameters()):
            p.grad = gr
        for pg in opt.param_groups:
            pg["lr"] = 1e-3 * mult * 0.5 * (1 + math.cos(math.pi * s / steps))
        opt.step()
        if (s + 1) % 20 == 0:
            with torch.no_grad():
                losses.append([s + 1, F.cross_entropy(model(xt), yt).item()])
    with torch.no_grad():
        acc = (model(xt).argmax(1) == yt).float().mean().item()
    return model, losses, acc, pos


def main():
    out = {}
    img = lambda n: torch.from_numpy(idx(n).reshape(-1, 784) / np.float32(255))
    lab = lambda n: torch.from_numpy(idx(n).astype(np.int64))
    x, y = img("train-images-idx3-ubyte"), lab("train-labels-idx1-ubyte")
    xt, yt = img("t10k-images-idx3-ubyte"), lab("t10k-labels-idx1-ubyte")

    print("1) 同一批 96 个样本，分给不同数目的工人，梯度和一个人算完全部相比")
    model = net()
    full = grads(model, x[:96], y[:96], [96])
    out["grad"] = []
    for w in [2, 3, 4, 6, 8]:
        g = grads(model, x[:96], y[:96], split(96, w))
        d = max((a - b).abs().max().item() for a, b in zip(full, g))
        rel = d / max(a.abs().max().item() for a in full)
        out["grad"].append([w, d, rel])
        print(f"   {w} 个工人，每人 {96 // w:>2} 个：梯度最大差 {d:.1e}"
              f"（相对于梯度本身 {rel:.1e}）")

    print("\n2) 6 万个样本，4 个工人每步各取 32 个；第 200 步时 3 号工人掉线")
    N, B, W, k = 60000, 32, 4, 200
    perm = np.random.default_rng(0).permutation(N)
    seen = np.zeros(N, int)
    for s in range(k):                    # 掉线前：每个工人从自己那份里依次取
        for r in range(W):
            seen[perm[r::W][s * B:(s + 1) * B]] += 1
    used = k * B * W

    def report(name, extra):
        c = seen.copy()
        for ids in extra:
            c[ids] += 1
        dup, miss = int((c > 1).sum()), int((c == 0).sum())
        out.setdefault("shard", []).append([name, dup, miss])
        print(f"   {pad(name, 36)} 用了两次的 {dup:>6}   一次没用的 {miss:>6}")

    report("按全局进度重新分（剩下的 3 人平分）", [perm[used:]])
    report("从头重新按 3 人分片（进度丢了）", [perm[r::3] for r in range(3)])
    report("剩下的人接着读各自的分片", [perm[r::W][k * B:] for r in range(3)])

    print("\n3) 1200 步，4 个工人各 32 个样本；第 600 步起只剩 3 个工人")
    print("   做法                          测试准确率  测试损失  权重和对照最大差")
    before = lambda s: s < 600
    plans = {"不掉线（对照）": lambda s: ([32] * 4, 1.0),
             "3 人各 32：全局批量变成 96":
                 lambda s: ([32] * (4 if before(s) else 3), 1.0),
             "3 人各 32，学习率乘 0.75":
                 lambda s: ([32] * 4, 1.0) if before(s) else ([32] * 3, 0.75),
             "3 人分 128（43/43/42）":
                 lambda s: ([32] * 4 if before(s) else split(128, 3), 1.0)}
    ref = None
    out["train"] = []
    for name, plan in plans.items():
        m, losses, acc, _ = train(x, y, xt, yt, plan)
        if ref is None:
            ref = m
        d = max((a - b).abs().max().item()
                for a, b in zip(ref.parameters(), m.parameters()))
        out["train"].append({"name": name, "losses": losses, "acc": acc, "diff": d})
        print(f"   {pad(name, 28)}{acc:8.2%}  {losses[-1][1]:8.4f}  {d:10.1e}")
    if len(sys.argv) > 1:
        json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False)


if __name__ == "__main__":
    main()
