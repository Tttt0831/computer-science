"""阶段 04 第 3 章：一个字符级的小 GPT（模型定义）。
结构：词元嵌入 + 位置嵌入 → L 个 Transformer 块（预归一化）→ LayerNorm → 输出层（与词元嵌入共享权重）。"""
import math

import torch
import torch.nn.functional as F
from torch import nn


class CausalSelfAttention(nn.Module):
    def __init__(self, E, H, p):
        super().__init__()
        self.H, self.p = H, p
        self.qkv = nn.Linear(E, 3 * E)                     # 一次算出 q、k、v
        self.proj = nn.Linear(E, E)                        # 输出投影，混合各个头
        self.drop = nn.Dropout(p)

    def forward(self, x, return_att=False):
        B, T, E = x.shape
        q, k, v = self.qkv(x).split(E, dim=-1)
        q, k, v = (t.view(B, T, self.H, E // self.H).transpose(1, 2) for t in (q, k, v))   # (B, H, T, E/H)
        att = None
        if return_att:                                     # 需要看权重时走手写的路径
            mask = torch.ones(T, T, dtype=torch.bool, device=x.device).triu(1)
            att = (q @ k.transpose(-2, -1) / math.sqrt(E // self.H)).masked_fill(mask, float("-inf")).softmax(-1)
            y = att @ v
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=self.p if self.training else 0.0)
        y = y.transpose(1, 2).reshape(B, T, E)
        return self.drop(self.proj(y)), att


class Block(nn.Module):
    """x + 注意力(LN(x))，再 x + MLP(LN(x))。"""
    def __init__(self, E, H, p):
        super().__init__()
        self.ln1, self.attn = nn.LayerNorm(E), CausalSelfAttention(E, H, p)
        self.ln2 = nn.LayerNorm(E)
        self.mlp = nn.Sequential(nn.Linear(E, 4 * E), nn.GELU(),
                                 nn.Linear(4 * E, E), nn.Dropout(p))

    def forward(self, x, return_att=False):
        a, att = self.attn(self.ln1(x), return_att)
        x = x + a                                          # 残差连接
        x = x + self.mlp(self.ln2(x))
        return x, att


class GPT(nn.Module):
    def __init__(self, V, T=128, E=192, L=4, H=6, p=0.2, pos=True):
        super().__init__()
        self.cfg = dict(V=V, T=T, E=E, L=L, H=H, p=p, pos=pos)
        self.T = T
        self.tok = nn.Embedding(V, E)
        self.pos = nn.Embedding(T, E) if pos else None     # 可学习的位置嵌入：每个位置一个向量
        self.drop = nn.Dropout(p)
        self.blocks = nn.ModuleList(Block(E, H, p) for _ in range(L))
        self.ln = nn.LayerNorm(E)
        self.head = nn.Linear(E, V, bias=False)
        self.head.weight = self.tok.weight                 # 输出层和词元嵌入共用一个矩阵
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
                if getattr(m, "bias", None) is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, idx, targets=None, return_att=False):
        B, T = idx.shape
        x = self.tok(idx)
        if self.pos is not None:
            x = x + self.pos(torch.arange(T, device=idx.device))
        x = self.drop(x)
        atts = []
        for b in self.blocks:
            x, a = b(x, return_att)
            atts.append(a)
        logits = self.head(self.ln(x))                     # (B, T, V)：每个位置对下一个词元的打分
        loss = None if targets is None else F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss, atts

    @torch.no_grad()
    def generate(self, idx, n, temperature=1.0, top_k=None, generator=None):
        for _ in range(n):
            logits = self(idx[:, -self.T:])[0][:, -1] / temperature    # 只要最后一个位置的预测
            if top_k:
                kth = logits.topk(top_k).values[:, [-1]]
                logits = logits.masked_fill(logits < kth, float("-inf"))
            nxt = torch.multinomial(logits.softmax(-1), 1, generator=generator)
            idx = torch.cat([idx, nxt], dim=1)
        return idx
