"""阶段 04 第 3 章：看看训练好的小 GPT 内部（先运行 train_gpt.py）。
1) 参数都在哪里；2) 学到的位置嵌入；3) 每个位置同时预测下一个字符；4) 各个注意力头在看哪里。
加 --json 会多输出一行网页用的数据（例句的注意力权重、位置相似度）。"""
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from corpus import load_corpus
from gpt import GPT

dev = "cuda" if torch.cuda.is_available() else "cpu"
ck = torch.load(Path(__file__).with_name("tiny_gpt.pt"), map_location=dev)
chars = ck["chars"]
stoi = {c: i for i, c in enumerate(chars)}
model = GPT(**ck["cfg"]).to(dev).eval()
model.load_state_dict(ck["model"])
E = ck["cfg"]["E"]

# 1) 参数
cnt = lambda m: sum(p.numel() for p in m.parameters())
b = model.blocks[0]
print(f"1) 词元嵌入 {cnt(model.tok):,}（输出层与它共用）  位置嵌入 {cnt(model.pos):,}  最后的 LayerNorm {cnt(model.ln):,}")
print(f"   每个块 {cnt(b):,} = qkv {cnt(b.attn.qkv):,} + 输出投影 {cnt(b.attn.proj):,} + MLP {cnt(b.mlp):,}"
      f" + LayerNorm {cnt(b.ln1) + cnt(b.ln2):,}")
print(f"   每个块的参数 = 12E² + 13E = {12 * E * E + 13 * E:,}（E = {E}）")
print(f"   {len(model.blocks)} 个块共 {cnt(model.blocks):,}；全部 {cnt(model):,}")

# 2) 位置嵌入：两个位置的向量有多像
P = F.normalize(model.pos.weight.detach(), dim=-1)         # (128, E)
sim = P @ P.T
print("\n2) 位置向量的余弦相似度，按两个位置的距离平均：")
for ds in ([1, 2, 4, 8], [16, 32, 64]):
    print("   " + "  ".join(f"距离 {d}: {sim.diagonal(d).mean().item():.2f}" for d in ds))

# 3) 每个位置都在预测下一个字符
vis = lambda c: {" ": "␣", "\n": "⏎"}.get(c, c)          # 打印时让空格和换行看得见
s = "进程切换时，内核要保存寄存器的值。"
x = torch.tensor([[stoi[c] for c in s]], device=dev)
with torch.no_grad():
    logits, _, atts = model(x, return_att=True)
p = logits[0].softmax(-1)
print(f"\n3) 输入“{s}”，每个位置预测下一个字符（前 3 名）：")
preds = []
for i in range(len(s) - 1):
    top = p[i].topk(3)
    tgt = p[i, stoi[s[i + 1]]].item()
    preds.append({"top": [[chars[j], round(v, 3)] for v, j in zip(top.values.tolist(), top.indices.tolist())], "p": round(tgt, 4), "nll": round(-math.log(tgt), 3)})
    print(f"   {s[:i + 1]:\u3000<16} → " + " ".join(f"{vis(c)}:{v:.2f}" for c, v in preds[-1]["top"])
          + f"   答案“{s[i + 1]}” {tgt:.4f}")
loss = F.cross_entropy(logits[0, :-1], x[0, 1:]).item()        # 就是训练时用的损失
print(f"   这句话的平均损失 {loss:.3f}")

# 4) 注意力头：在一段 128 个字符的验证集文字上，每个头平均把多少权重给了前一个字符、平均看多远
text = load_corpus()
data = torch.tensor([stoi[c] for c in text])
val = torch.cat(data.split(500)[9::10])                    # 和 train_gpt.py 相同的验证集
w = val[1000:1128][None].to(dev)
with torch.no_grad():
    _, _, atts128 = model(w, return_att=True)
T = w.shape[1]
pos = torch.arange(T, device=dev).float()
print(f"\n4) 128 个字符的验证文字上，各头给“前一个字符”的平均权重 / 平均看多远（只看第 8 个字符以后）：")
print(f"   作为对照，平均分配时前一个字符的权重是 {sum(1 / (i + 1) for i in range(8, T)) / (T - 8):.3f}，"
      f"平均距离是 {sum(i / 2 for i in range(8, T)) / (T - 8):.1f}")
for l, a in enumerate(atts128):
    a = a[0, :, 8:]                                        # (H, T-8, T)
    prev = torch.stack([a[:, i - 8, i - 1] for i in range(8, T)], 1).mean(1)
    dist = ((pos[8:, None] - pos[None, :]).clamp(min=0) * a).sum(-1).mean(1)
    print(f"   第 {l + 1} 层：前一个 " + " ".join(f"{v:.2f}" for v in prev.tolist())
          + "  距离 " + " ".join(f"{v:.0f}" for v in dist.tolist()))

if "--json" in sys.argv:
    print(json.dumps({"sent": s, "preds": preds,
                      "att": [[[[round(v, 3) for v in r] for r in hh] for hh in a[0].tolist()] for a in atts],
                      "pos": [[round(sim[i, j].item(), 3) for j in range(0, 128, 4)] for i in range(0, 128, 4)]}, ensure_ascii=False))
