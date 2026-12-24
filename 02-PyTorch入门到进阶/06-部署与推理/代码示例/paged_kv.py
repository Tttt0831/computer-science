"""阶段 06 第 3 章：分页的 KV 缓存（PagedAttention 的思路）。
1) 按最大长度连续预留 vs 按 16 个词元一块按需分配：1000 个请求的长度分布下，各浪费多少，能同时放多少个请求；
2) 在小 GPT 上实现分页缓存：k、v 存在打乱的物理块里，用块表把逻辑位置翻译成（物理块，块内偏移）；
   三个请求交替生成，和连续缓存生成的文字是否一样；
3) 共享前缀：两个请求有同样的 48 个字开头，块表指向同一批物理块，省下多少块。
加 --json FILE 把画图用的数据存下来。"""
import json
import sys

import torch
import torch.nn.functional as F

from common import dev, get_gpt
from llm_infer import KVCache, generate_cached

BS = 16                                               # 每块放 16 个词元
J = {}

# ---------- 1) 连续预留 vs 分页 ----------
g = torch.Generator().manual_seed(0)
P = (32 * 32 ** torch.rand(1000, generator=g)).long()   # 提示 32 ~ 1024
n = (8 * 64 ** torch.rand(1000, generator=g)).long()    # 生成 8 ~ 512
L = P + n
MAXLEN, POOL = 2048, 65536
paged = (L + BS - 1) // BS * BS
print(f"1) 1000 个请求，提示 + 生成的长度：平均 {L.float().mean():.0f}，中位数 {L.median()}，"
      f"最长 {L.max()}")
print(f"   最长允许 {MAXLEN} 个词元；KV 缓存一共能放 {POOL:,d} 个词元")
print("   做法                     每个请求占的格子   真正用到   能同时放的请求")
J["frag"] = []
for name, occ in [(f"连续预留 {MAXLEN} 格", torch.full_like(L, MAXLEN)),
                  ("理想：事先知道长度", L),
                  (f"分页，每块 {BS} 格", paged)]:
    print(f"   {name:<{24 - sum(ord(c) > 127 for c in name)}} {occ.float().mean():12.0f}"
          f"   {(L.float() / occ).mean():8.1%}   {POOL / occ.float().mean():12.1f}")
    J["frag"].append([name, round(occ.float().mean().item(), 1), round((L.float() / occ).mean().item(), 4),
                      round(POOL / occ.float().mean().item(), 1)])
J["lens"] = L.tolist()[:200]
print(f"   分页时每个请求平均只在最后一块里空着 {(paged - L).float().mean():.1f} 格")


# ---------- 2) 分页缓存 ----------
class PagedKV:
    """物理块池：k、v 各一块形状 (层数, 块数, H, BS, d) 的显存。空闲块故意打乱顺序。"""
    def __init__(self, model, n_blocks, seed=0):
        c, w = model.cfg, model.tok.weight
        shape = (c["L"], n_blocks, c["H"], BS, c["E"] // c["H"])
        self.k = torch.zeros(shape, dtype=w.dtype, device=w.device)
        self.v = torch.zeros_like(self.k)
        self.free = torch.randperm(n_blocks, generator=torch.Generator().manual_seed(seed)).tolist()
        self.ref = [0] * n_blocks                     # 每块被几个序列用着

    def alloc(self):
        b = self.free.pop()
        self.ref[b] = 1
        return b

    def release(self, table):
        for b in table:
            self.ref[b] -= 1
            if self.ref[b] == 0:
                self.free.append(b)


@torch.no_grad()
def forward_paged(model, idx, kv, table, pos):
    """和 forward_cached 做的事一样，只是 k、v 存在分散的物理块里：
    逻辑位置 p 在物理块 table[p // BS] 的第 p % BS 格。块不够时按需再要一块。"""
    t = idx.shape[1]
    while len(table) * BS < pos + t:
        table.append(kv.alloc())
    p = torch.arange(pos, pos + t, device=dev)
    tb = torch.tensor(table, device=dev)
    blk, off = tb[p // BS], p % BS                    # 地址翻译：(物理块, 块内偏移)
    mask = None
    if t > 1:
        mask = torch.arange(pos + t, device=dev)[None, :] <= p[:, None]
    x = model.tok(idx) + model.pos(p)
    for i, b in enumerate(model.blocks):
        a, E = b.attn, x.shape[-1]
        q, k, v = a.qkv(b.ln1(x)).split(E, dim=-1)
        q, k, v = (z.view(1, t, a.H, -1).transpose(1, 2) for z in (q, k, v))
        kv.k[i, blk, :, off] = k[0].transpose(0, 1)   # 写进各自的物理块，(t, H, d)
        kv.v[i, blk, :, off] = v[0].transpose(0, 1)
        # 按块表把各块拼回连续的一段：(块数, H, BS, d) → (1, H, 块数 × BS, d)
        gather = lambda c: c[i, tb].transpose(0, 1).flatten(1, 2)[None, :, :pos + t]
        K, V = gather(kv.k), gather(kv.v)
        y = F.scaled_dot_product_attention(q, K, V, attn_mask=mask)
        x = x + a.proj(y.transpose(1, 2).reshape(1, t, E))
        x = x + b.mlp(b.ln2(x))
    return model.head(model.ln(x[:, -1:]))


torch.backends.cuda.matmul.allow_tf32 = False
model, chars, stoi, val = get_gpt()
dec = lambda ids: "".join(chars[i] for i in ids).replace("\n", "⏎")
enc = lambda s: torch.tensor([[stoi[c] for c in s]], device=dev)
kv = PagedKV(model, 64)
prompts = ["进程和线程的区别", "页表把虚拟地址翻译成物理地址，", "TCP 的三次握手"]
N_GEN = 40
seqs = [{"ids": enc(s), "table": [], "out": []} for s in prompts]
for s in seqs:                                        # 预填充
    nxt = forward_paged(model, s["ids"], kv, s["table"], 0)[0, -1].argmax().item()
    s["out"].append(nxt)
for step in range(N_GEN - 1):                         # 三个序列轮流各生成一个字
    for s in seqs:
        pos = s["ids"].shape[1] + len(s["out"]) - 1
        tok = torch.tensor([[s["out"][-1]]], device=dev)
        s["out"].append(forward_paged(model, tok, kv, s["table"], pos)[0, -1].argmax().item())
print("\n2) 三个请求交替生成，每个 40 个字。块表（逻辑块 0, 1, 2, … 对应的物理块）：")
same = 0
for s, pr in zip(seqs, prompts):
    solo = generate_cached(model, s["ids"], N_GEN, KVCache(model, 1))[0, s["ids"].shape[1]:].tolist()
    same += solo == s["out"]
    print(f"   “{pr}” {s['ids'].shape[1] + N_GEN} 个词元 → 物理块 {s['table']}")
    print(f"      生成：{dec(s['out'][:24])}……")
used = 64 - len(kv.free)
ntok = sum(s["ids"].shape[1] + N_GEN - 1 for s in seqs)     # 最后生成的字还没送进模型
print(f"   和连续缓存生成的文字一样：{same} / 3")
print(f"   用了 {used} 块 = {used * BS} 格，存了 {ntok} 个词元的 k、v")
J["tables"] = [{"prompt": pr, "len": s["ids"].shape[1] + N_GEN, "table": s["table"]}
               for s, pr in zip(seqs, prompts)]
J["same"] = same
for s in seqs:
    kv.release(s["table"])

# ---------- 3) 共享前缀 ----------
system = val[1000:1048].to(dev)[None]                 # 两个请求共同的 48 个字的开头（正好 3 块）
users = [enc("问：什么是死锁？"), enc("问：什么是缓存？")]
pre_table = []
forward_paged(model, system, kv, pre_table, 0)        # 前缀只算一次、只存一份
outs, tables = [], []
for u in users:
    tbl = list(pre_table)                             # 块表复制一份，指向同样的物理块
    for b in pre_table:
        kv.ref[b] += 1
    out = [forward_paged(model, u, kv, tbl, 48)[0, -1].argmax().item()]
    for i in range(N_GEN - 1):
        tok = torch.tensor([[out[-1]]], device=dev)
        out.append(forward_paged(model, tok, kv, tbl, 48 + u.shape[1] + i)[0, -1].argmax().item())
    outs.append(out)
    tables.append(tbl)
same = sum(generate_cached(model, torch.cat([system, u], 1), N_GEN, KVCache(model, 1))[0, 48 + u.shape[1]:]
           .tolist() == o for u, o in zip(users, outs))
lens = [48 + u.shape[1] + N_GEN for u in users]
alone = sum((x + BS - 1) // BS for x in lens)
shared = 64 - len(kv.free)
print(f"\n3) 两个请求共用 48 个字的开头（3 块），各自再加一句问题、生成 {N_GEN} 个字：")
for u, t in zip(users, tables):
    print(f"   “{dec(u[0].tolist())}” 块表 {t}")
print(f"   前 3 块是同一批物理块，引用计数 {[kv.ref[b] for b in pre_table]}"
      f"（前缀自己 1 次，两个请求各 1 次）")
print(f"   不共享要 {alone} 块，共享只用 {shared} 块；前缀的 48 个字也只预填充了一次")
print(f"   和不共享时生成的文字一样：{same} / 2")
J["share"] = {"tables": tables, "alone": alone, "shared": shared, "same": same}

if "--json" in sys.argv:
    with open(sys.argv[sys.argv.index("--json") + 1], "w", encoding="utf-8") as f:
        json.dump({"paged_kv": J}, f, ensure_ascii=False)
