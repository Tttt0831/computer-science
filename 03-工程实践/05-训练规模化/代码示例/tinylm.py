"""第 3 章：一个字节级的小 GPT，和“给定参数量与词元数训练一次”的函数。

结构和 02 门课第 4 阶段的 GPT 相同（预归一化、输出层与嵌入共享权重），
只是更小、没有 dropout。参数量 N 只数 Transformer 块里的参数，不含嵌入
（和 Kaplan 等人的约定一致）。训练的计算量按 C ≈ 6·N·D 估计：
D 是训练用的词元数，每个词元前向约 2N、反向约 4N 次浮点运算。"""
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

V, T = 256, 64                          # 词表：256 个字节；上下文：64 个字节


class Block(nn.Module):
    def __init__(self, E, H):
        super().__init__()
        self.H = H
        self.ln1, self.ln2 = nn.LayerNorm(E), nn.LayerNorm(E)
        self.qkv, self.proj = nn.Linear(E, 3 * E), nn.Linear(E, E)
        self.mlp = nn.Sequential(nn.Linear(E, 4 * E), nn.GELU(),
                                 nn.Linear(4 * E, E))

    def forward(self, x):
        B, T_, E = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(E, dim=-1)
        q, k, v = (t.view(B, T_, self.H, -1).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(y.transpose(1, 2).reshape(B, T_, E))
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, E, L, H=None):
        super().__init__()
        self.tok, self.pos = nn.Embedding(V, E), nn.Embedding(T, E)
        H = H or max(1, E // 16)                   # 每个头 16 维
        self.blocks = nn.ModuleList(Block(E, H) for _ in range(L))
        self.ln = nn.LayerNorm(E)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
                if getattr(m, "bias", None) is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, idx, targets):
        x = self.tok(idx) + self.pos.weight[: idx.shape[1]]
        for b in self.blocks:
            x = b(x)
        logits = self.ln(x) @ self.tok.weight.T    # 输出层与嵌入共用一个矩阵
        return F.cross_entropy(logits.reshape(-1, V), targets.reshape(-1))


def n_params(E, L):
    """不含嵌入的参数量：每块 12E² 个权重，加上偏置和 LayerNorm。"""
    return L * (12 * E * E + 13 * E) + 2 * E


def evaluate(model, val):
    """验证集上每个字节的平均损失（单位：nat）：
    把验证集切成不重叠的 64 字节窗口，全部算一遍。"""
    n = (len(val) - 1) // T
    x = torch.from_numpy(val[: n * T].astype(np.int64)).view(n, T)
    y = torch.from_numpy(val[1: n * T + 1].astype(np.int64)).view(n, T)
    model.eval()
    with torch.no_grad():
        tot = sum(model(x[i:i + 256], y[i:i + 256]).item() * len(x[i:i + 256])
                  for i in range(0, n, 256))
    model.train()
    return tot / n


def train(data, E, L, tokens, lr, seed=0, batch=16, evals=0, threads=4):
    """用 tokens 个词元训练一个 E 宽、L 层的模型。
    学习率先线性升温，再余弦衰减到十分之一。
    evals > 0 时在训练过程中按对数间隔评估 evals 次，返回损失曲线。"""
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr, va = data
    model = GPT(E, L)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95),
                            weight_decay=0.1)
    steps = max(1, tokens // (batch * T))
    warm = max(1, steps // 50)
    def lr_at(s):
        if s < warm:
            return lr * (s + 1) / warm
        frac = (s - warm) / max(1, steps - warm)
        return lr * (0.1 + 0.45 * (1 + math.cos(math.pi * frac)))
    marks = set()
    if evals:
        marks = set(np.unique(np.geomspace(1, steps, evals).astype(int)))
    curve, t0 = [], time.time()
    for s in range(steps):
        for gr in opt.param_groups:
            gr["lr"] = lr_at(s)
        off = rng.integers(0, len(tr) - T - 1, batch)
        x = np.stack([tr[o:o + T] for o in off]).astype(np.int64)
        y = np.stack([tr[o + 1:o + T + 1] for o in off]).astype(np.int64)
        x, y = torch.from_numpy(x), torch.from_numpy(y)
        loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if s + 1 in marks:
            curve.append(((s + 1) * batch * T, evaluate(model, va)))
    if curve and curve[-1][0] == steps * batch * T:
        val = curve[-1][1]
    else:
        val = evaluate(model, va)
    N = n_params(E, L)
    D = steps * batch * T
    return {"E": E, "L": L, "N": N, "D": D, "C": 6 * N * D, "lr": lr, "seed": seed,
            "val": val, "train_last": loss.item(), "curve": curve,
            "secs": round(time.time() - t0, 1)}
