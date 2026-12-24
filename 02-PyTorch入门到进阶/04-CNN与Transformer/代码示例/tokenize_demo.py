"""阶段 04 第 3 章：词元与嵌入。
1) 字符级词表：每个字符一个编号；
2) 字节对合并（BPE 的核心）：反复把最常见的相邻一对合成一个新词元；
3) 嵌入层就是查表：nn.Embedding 等于独热向量乘以权重矩阵。"""
import json
import math
import sys
import time
from collections import Counter

import torch
import torch.nn.functional as F
from torch import nn

from corpus import load_corpus

text = load_corpus()
chars = sorted(set(text))
stoi = {c: i for i, c in enumerate(chars)}
print(f"1) 语料 {len(text):,} 个字符，字符级词表 {len(chars)} 个")
top = Counter(text).most_common(6)
print("   最常见的字符：", "  ".join(f"{c!r}:{n}" for c, n in top))
s = "计算机执行一条指令，要先从内存读取数据。"
print(f"   例句“{s[:6]}…”的编号：", [stoi[c] for c in s][:6], f"…（共 {len(s)} 个）")
print(f"   随机猜下一个字符的交叉熵 = ln({len(chars)}) = {math.log(len(chars)):.3f}")

# 2) 字节对合并：在字符序列上做 300 次
seq = [stoi[c] for c in text]
vocab = {i: c for i, c in enumerate(chars)}
merges = []
t0 = time.time()
for step in range(300):
    pairs = Counter(zip(seq, seq[1:]))
    (a, b), n = pairs.most_common(1)[0]
    new = len(vocab)
    vocab[new] = vocab[a] + vocab[b]
    merges.append((a, b, new, n))
    out, i = [], 0
    while i < len(seq):                                       # 把所有 (a, b) 替换成 new
        if i + 1 < len(seq) and seq[i] == a and seq[i + 1] == b:
            out.append(new); i += 2
        else:
            out.append(seq[i]); i += 1
    seq = out
    if step + 1 in (10, 50, 100, 200, 300):
        print(f"   合并 {step + 1:3d} 次：词表 {len(vocab)}，序列长度 {len(seq):,}（原来的 {len(seq) / len(text):.1%}）")
print("2) 第 1-10 次合并：", " ".join(f"{vocab[m[2]]!r}" for m in merges[:10]))
print("   第 11-20 次：", " ".join(f"{vocab[m[2]]!r}" for m in merges[10:20]))
print("   第 291-300 次：", " ".join(f"{vocab[m[2]]!r}" for m in merges[290:]))


def encode(s):
    ids = [stoi[c] for c in s]
    for a, b, new, _ in merges:                               # 按学到的顺序依次合并
        out, i = [], 0
        while i < len(ids):
            if i + 1 < len(ids) and ids[i] == a and ids[i + 1] == b:
                out.append(new); i += 2
            else:
                out.append(ids[i]); i += 1
        ids = out
    return ids


ids = encode(s)
print(f"   例句切成 {len(ids)} 个词元：", "|".join(vocab[i] for i in ids))
print(f"   （用时 {time.time() - t0:.0f} 秒）")

# 3) 嵌入层就是查表
torch.manual_seed(0)
emb = nn.Embedding(len(chars), 8)
idx = torch.tensor([stoi[c] for c in "计算机"])
onehot = F.one_hot(idx, len(chars)).float()                  # (3, 1565)
print(f"\n3) 嵌入层权重 {tuple(emb.weight.shape)}；查表与独热向量乘矩阵相同：",
      torch.allclose(emb(idx), onehot @ emb.weight))
print("   “计”的编号", idx[0].item(), "→ 嵌入向量就是权重矩阵的第", idx[0].item(), "行")

if "--json" in sys.argv:                                   # 给网页用：合并 k 次之后例句怎样切分
    full = merges
    seg = {}
    for k in [0, 10, 50, 100, 200, 300]:
        merges = full[:k]
        seg[k] = [vocab[i] for i in encode(s)]
    merges = full
    print(json.dumps({"seg": seg, "merges": [vocab[m[2]] for m in full[:40]], "ids": [stoi[c] for c in s]}, ensure_ascii=False))
