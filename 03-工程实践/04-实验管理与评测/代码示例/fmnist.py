"""第 2 章的公共部分：FashionMNIST 上的一个小全连接网络。
朴素贝叶斯每次训练结果都一样，看不出“随机性”；神经网络的初始权重、
数据的顺序、dropout 都是随机的，同一份配置跑两次，结果就不一样。
数据用 02 PyTorch 课程下载好的 FashionMNIST，训练集最后 1 万张留作验证集。
"""
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.normpath(os.path.join(HERE, "..", "..", "..", "02-PyTorch入门到进阶",
                                    "data", "FashionMNIST", "raw"))
torch.set_num_threads(4)

BASE = {"hidden": 256, "layers": 1, "dropout": 0.0, "lr": 1e-3, "wd": 0.0,
        "epochs": 3, "batch": 128, "norm": True, "shift": 0, "cosine": False}


def _idx(name):
    with open(os.path.join(RAW, name), "rb") as f:
        data = f.read()
    ndim = data[3]
    dims = [int.from_bytes(data[4 + 4 * i: 8 + 4 * i], "big") for i in range(ndim)]
    return np.frombuffer(data, np.uint8, offset=4 + 4 * ndim).reshape(dims)


def load():
    """返回 (训练 5 万, 验证 1 万, 测试 1 万)，每份是 (图像 uint8, 标签)。"""
    xtr, ytr = _idx("train-images-idx3-ubyte"), _idx("train-labels-idx1-ubyte")
    xte, yte = _idx("t10k-images-idx3-ubyte"), _idx("t10k-labels-idx1-ubyte")
    t = lambda a: torch.from_numpy(a.copy())
    return ((t(xtr[:50000]), t(ytr[:50000]).long()),
            (t(xtr[50000:]), t(ytr[50000:]).long()),
            (t(xte), t(yte).long()))


class MLP(nn.Module):
    def __init__(self, hidden, layers, dropout):
        super().__init__()
        dims = [784] + [hidden] * layers
        self.hidden = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims, dims[1:]))
        self.out = nn.Linear(dims[-1], 10)
        self.dropout = dropout

    def forward(self, x):
        for lin in self.hidden:
            x = F.dropout(F.relu(lin(x)), self.dropout, self.training)
        return self.out(x)


def shift(x, k, g):
    """每张图随机平移 −k..k 个像素（数据增强），x 形状 (B, 28, 28)。"""
    B = x.shape[0]
    pad = F.pad(x, (k, k, k, k))
    dx = torch.randint(0, 2 * k + 1, (B,), generator=g)
    dy = torch.randint(0, 2 * k + 1, (B,), generator=g)
    r = torch.arange(28)
    rows = (dy[:, None] + r[None, :])[:, :, None]
    cols = (dx[:, None] + r[None, :])[:, None, :]
    return pad[torch.arange(B)[:, None, None], rows, cols]


def prep(x, cfg):
    x = x.float() / 255
    if cfg["norm"]:
        x = (x - 0.286) / 0.353          # 训练集像素的均值和标准差
    return x.reshape(len(x), -1)


def train(data, cfg=None, seed_init=0, seed_data=0, **over):
    """seed_init 决定初始权重；seed_data 决定数据顺序、dropout 和数据增强。
    返回 {"val": 验证集上每张图对不对, "test": 测试集上每张图对不对, ...}。"""
    cfg = dict(BASE, **(cfg or {}), **over)
    (xtr, ytr), (xva, yva), (xte, yte) = data
    torch.manual_seed(seed_init)
    model = MLP(cfg["hidden"], cfg["layers"], cfg["dropout"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                            weight_decay=cfg["wd"])
    g = torch.Generator().manual_seed(seed_data)
    torch.manual_seed(10_000 + seed_data)          # dropout 用全局随机数
    n, B = len(ytr), cfg["batch"]
    steps = cfg["epochs"] * ((n + B - 1) // B)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, (lambda s: 0.5 * (1 + np.cos(np.pi * s / steps))) if cfg["cosine"]
        else (lambda s: 1.0))
    t0 = time.time()
    model.train()
    for _ in range(cfg["epochs"]):
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, B):
            idx = perm[i:i + B]
            x = xtr[idx]
            if cfg["shift"]:
                x = shift(x, cfg["shift"], g)
            loss = F.cross_entropy(model(prep(x, cfg)), ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    model.eval()
    with torch.no_grad():
        qv = F.softmax(model(prep(xva, cfg)), 1)
        qt = F.softmax(model(prep(xte, cfg)), 1)
    pv, pt = qv.argmax(1), qt.argmax(1)
    return {"val": (pv == yva).numpy(), "test": (pt == yte).numpy(),
            "pred": pt.numpy(), "prob_val": qv.numpy(), "prob_test": qt.numpy(),
            "secs": time.time() - t0}
