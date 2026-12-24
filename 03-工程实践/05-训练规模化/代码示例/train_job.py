"""第 1、2 章：一个“训练作业”。在 FashionMNIST 上训练一个带 dropout 的小网络，
学习率余弦衰减，每个 epoch 重新打乱数据；可以定期存检查点，也可以从检查点接着跑。

每到一个阶段就向标准输出打印一行 JSON（距进程开始的秒数、阶段名），job_life.py 和
resume_demo.py 读这些行。--keep 决定检查点里存哪些东西（第 2 章比较它们）：
  weights  只存模型权重
  optim    再加优化器状态（Adam 的一阶、二阶矩）
  sched    再加学习率调度的位置（不存的话，续训时余弦调度从头开始，
           在剩下的步数里重新衰减一遍）
  data     再加数据读到哪里（第几个 epoch、这个 epoch 的打乱顺序、读到第几批）
  rng      再加随机数生成器的状态（dropout 用它）"""
import time

T0 = time.time()                                          # 尽量早：从这里开始计时

import argparse
import hashlib
import json
import os
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

LEVELS = ["weights", "optim", "sched", "data", "rng"]
RAW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..",
                   "02-PyTorch入门到进阶", "data", "FashionMNIST", "raw")


def mark(phase, **kw):
    t = round(time.time() - T0, 4)
    print(json.dumps({"t": t, "phase": phase, **kw}), flush=True)


if __name__ == "__main__":
    mark("import")                     # 被别的脚本导入时不打印


def idx(name):
    with open(os.path.join(RAW, name), "rb") as f:
        b = f.read()
    dims = [int.from_bytes(b[4 + 4 * i: 8 + 4 * i], "big") for i in range(b[3])]
    return np.frombuffer(b, np.uint8, offset=4 + 4 * b[3]).reshape(dims)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1, self.l2 = nn.Linear(784, 512), nn.Linear(512, 256)
        self.out = nn.Linear(256, 10)

    def forward(self, x):
        x = F.dropout(F.relu(self.l1(x)), 0.3, self.training)
        x = F.dropout(F.relu(self.l2(x)), 0.3, self.training)
        return self.out(x)


def weights_hash(model):
    h = hashlib.sha256()
    for k, v in model.state_dict().items():
        h.update(k.encode())
        h.update(v.numpy().tobytes())
    return h.hexdigest()[:12]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--stop", type=int, default=None, help="跑到这一步就退出")
    ap.add_argument("--ckpt", default=None, help="检查点文件")
    ap.add_argument("--every", type=int, default=0, help="每多少步存一次检查点")
    ap.add_argument("--keep", default="rng", choices=LEVELS)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--log", type=int, default=50, help="每多少步打印一次训练损失")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default=None, help="结束时把权重存到这个文件")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    img = lambda n: torch.from_numpy(idx(n).reshape(-1, 784) / np.float32(255))
    lab = lambda n: torch.from_numpy(idx(n).astype(np.int64))
    x, y = img("train-images-idx3-ubyte"), lab("train-labels-idx1-ubyte")
    xt, yt = img("t10k-images-idx3-ubyte"), lab("t10k-labels-idx1-ubyte")
    mark("data", n=len(x))

    torch.manual_seed(0)
    model = Net()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    B, n = 128, len(x)
    step, epoch, pos, s0 = 0, 0, 0, 0          # s0：学习率调度从哪一步开始算
    lr_at = lambda s: 5e-4 * (1 + math.cos(math.pi * (s - s0) / (a.steps - s0)))
    gen = torch.Generator().manual_seed(1)     # 打乱数据用
    perm = torch.randperm(n, generator=gen)
    mark("model")

    level = LEVELS.index(a.keep)
    if a.resume and a.ckpt and os.path.exists(a.ckpt):
        ck = torch.load(a.ckpt, weights_only=False)
        model.load_state_dict(ck["model"])
        if "optim" in ck:
            opt.load_state_dict(ck["optim"])
        step = ck["step"]                      # 走到第几步总是知道的（日志里也有）
        if "sched" not in ck:
            s0 = step
        if "data" in ck:
            d = ck["data"]
            epoch, pos, perm = d["epoch"], d["pos"], d["perm"]
            gen.set_state(d["gen"])
        if "rng" in ck:
            torch.set_rng_state(ck["rng"])
        mark("restore", step=step, keys=sorted(ck))
    else:
        torch.manual_seed(12345)        # dropout 的随机数（续训时从检查点恢复）

    def save():
        t = time.time()
        ck = {"model": model.state_dict(), "step": step}
        if level >= 1:
            ck["optim"] = opt.state_dict()
        if level >= 2:
            ck["sched"] = {"s0": s0}
        if level >= 3:
            ck["data"] = {"epoch": epoch, "pos": pos, "perm": perm,
                          "gen": gen.get_state()}
        if level >= 4:
            ck["rng"] = torch.get_rng_state()
        tmp = a.ckpt + ".tmp"
        torch.save(ck, tmp)
        os.replace(tmp, a.ckpt)        # 先写临时文件再改名：写到一半断电也不会坏
        mark("ckpt", step=step, secs=round(time.time() - t, 4),
             bytes=os.path.getsize(a.ckpt))

    model.train()
    stop = a.stop or a.steps
    while step < stop:
        if pos + B > n:                        # 一个 epoch 结束，重新打乱
            epoch, pos = epoch + 1, 0
            perm = torch.randperm(n, generator=gen)
        idxs = perm[pos: pos + B]
        pos += B
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        loss = F.cross_entropy(model(x[idxs]), y[idxs])
        opt.zero_grad()
        loss.backward()
        opt.step()
        step += 1
        if step == 1:
            mark("first_step")
        if a.log and step % a.log == 0:
            mark("step", step=step, loss=round(loss.item(), 5))
        if a.every and step % a.every == 0 and a.ckpt:
            save()
    if a.stop and a.ckpt and not a.every:
        save()
    model.eval()
    with torch.no_grad():
        logits = model(xt)
        acc = (logits.argmax(1) == yt).float().mean().item()
        test_loss = F.cross_entropy(logits, yt).item()
    if a.out:
        torch.save(model.state_dict(), a.out)
    mark("done", step=step, acc=round(acc, 4), test_loss=round(test_loss, 5),
         hash=weights_hash(model), epoch=epoch)


if __name__ == "__main__":
    main()
