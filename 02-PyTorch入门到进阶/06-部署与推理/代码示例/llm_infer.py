"""阶段 06 第 3 章的小推理引擎：给阶段 04 的 GPT 加上 KV 缓存。
不改 gpt.py：直接用它的子模块（tok、pos、blocks、ln、head）把前向重新写一遍，
多做的只有一件事：把每层算出的 k、v 存起来，下一步接着用。"""
import torch
import torch.nn.functional as F

from common import GPT, dev

BW = 151.9      # 阶段 05 在本机实测的显存带宽，GB/s
PEAK = 9.34     # 阶段 05 在本机实测的 FP16 矩阵乘法算力，TFLOP/s


def gpt2_small(device=dev, dtype=torch.bfloat16, seed=0):
    """和 GPT-2 small 一样大小的模型（1.24 亿个参数，12 层，768 维，词表 50257）。
    权重是随机的，生成的内容没有意义；但每一步的计算量和真模型一样，
    用来测时间和显存。"""
    torch.manual_seed(seed)
    return GPT(V=50257, T=1024, E=768, L=12, H=12, p=0.0).to(device, dtype).eval()


class KVCache:
    """预先分配好的缓存：每层一对形状 (B, H, Tmax, d) 的张量，k 和 v 各一份。"""
    def __init__(self, model, B, Tmax=None):
        c, w = model.cfg, model.tok.weight
        shape = (c["L"], B, c["H"], Tmax or c["T"], c["E"] // c["H"])
        self.k = torch.zeros(shape, dtype=w.dtype, device=w.device)
        self.v = torch.zeros_like(self.k)

    def nbytes(self):
        return 2 * self.k.numel() * self.k.element_size()

    def slot(self, b):
        """第 b 个序列那一格的视图：往视图里写，就是往整块缓存里写。"""
        view = object.__new__(KVCache)
        view.k, view.v = self.k[:, b:b + 1], self.v[:, b:b + 1]
        return view


@torch.no_grad()
def forward_cached(model, idx, cache, pos, last_only=False):
    """idx 是 (B, t) 个新词元，位置是 pos ~ pos+t-1。每层先把它们的 k、v 写进缓存，
    再让它们的 q 和缓存里 0 ~ pos+t-1 的 k、v 做注意力。
    t > 1 是预填充（一次处理整段提示），t = 1 是解码（每步一个词元）。"""
    B, t = idx.shape
    ar = lambda a, b: torch.arange(a, b, device=idx.device)
    x = model.tok(idx) + model.pos(ar(pos, pos + t))
    mask = None
    if t > 1:                                   # 第 i 个新词元只看位置 0 ~ pos+i
        mask = ar(0, pos + t)[None, :] <= ar(pos, pos + t)[:, None]
    for i, blk in enumerate(model.blocks):
        a, E = blk.attn, x.shape[-1]
        q, k, v = a.qkv(blk.ln1(x)).split(E, dim=-1)
        q, k, v = (z.view(B, t, a.H, -1).transpose(1, 2) for z in (q, k, v))
        cache.k[i, :B, :, pos:pos + t] = k      # 存起来，形状 (B, H, t, d)
        cache.v[i, :B, :, pos:pos + t] = v
        K, V = cache.k[i, :B, :, :pos + t], cache.v[i, :B, :, :pos + t]
        y = F.scaled_dot_product_attention(q, K, V, attn_mask=mask)
        x = x + a.proj(y.transpose(1, 2).reshape(B, t, E))
        x = x + blk.mlp(blk.ln2(x))
    if last_only:                               # 生成时只需要最后一个位置的打分
        x = x[:, -1:]
    return model.head(model.ln(x))


def next_token(logits):
    return logits[:, -1].argmax(-1, keepdim=True)          # 贪心：取打分最高的


@torch.no_grad()
def generate_nocache(model, idx, n, scratch):
    """不用缓存：每一步都把整个序列从头算一遍（scratch 是草稿，每步被覆盖）。"""
    for _ in range(n):
        nxt = next_token(forward_cached(model, idx, scratch, 0, last_only=True))
        idx = torch.cat([idx, nxt], dim=1)
    return idx


@torch.no_grad()
def generate_cached(model, idx, n, cache):
    """用缓存：先预填充整段提示，之后每步只算新的一个词元。"""
    P = idx.shape[1]
    out = [idx, next_token(forward_cached(model, idx, cache, 0, last_only=True))]
    for i in range(n - 1):
        out.append(next_token(forward_cached(model, out[-1], cache, P + i)))
    return torch.cat(out, dim=1)


@torch.no_grad()
def decode_step(model, tok, cache, pos):
    """每个序列各前进一个词元。tok 是 (B, 1)，pos 是 (B,)：每个序列有自己的位置。
    注意力总是看整块缓存，用掩码挡住还没写到的格子。张量的形状不随位置变化，
    所以这一步可以录成 CUDA Graph；代价是每步都要读整块缓存。"""
    B = tok.shape[0]
    rows = torch.arange(B, device=tok.device)
    cols = torch.arange(cache.k.shape[3], device=tok.device)
    mask = (cols[None, :] <= pos[:, None])[:, None, None, :]   # (B, 1, 1, Tmax)
    x = model.tok(tok) + model.pos(pos)[:, None]
    for i, blk in enumerate(model.blocks):
        a, E = blk.attn, x.shape[-1]
        q, k, v = a.qkv(blk.ln1(x)).split(E, dim=-1)
        q, k, v = (z.view(B, 1, a.H, -1).transpose(1, 2) for z in (q, k, v))
        cache.k[i, rows, :, pos] = k[:, :, 0]   # 第 b 个序列写进自己的第 pos[b] 格
        cache.v[i, rows, :, pos] = v[:, :, 0]
        K, V = cache.k[i, :B], cache.v[i, :B]
        y = F.scaled_dot_product_attention(q, K, V, attn_mask=mask)
        x = x + a.proj(y.transpose(1, 2).reshape(B, 1, E))
        x = x + blk.mlp(blk.ln2(x))
    return model.head(model.ln(x))


class GraphedDecode:
    """把 decode_step 录成一张 CUDA Graph。之后每一步只要把新词元和位置拷进
    固定的输入张量，再让 GPU 把录好的一百多个核函数原样重放，
    省掉 Python 逐个发射的开销。录制前的预热会写缓存的第 0 格，
    所以要在预填充之前创建。"""
    def __init__(self, model, cache, B):
        w = model.tok.weight
        self.tok = torch.zeros(B, 1, dtype=torch.long, device=w.device)
        self.pos = torch.zeros(B, dtype=torch.long, device=w.device)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):                   # 在旁路的流上预热几次
            for _ in range(3):
                decode_step(model, self.tok, cache, self.pos)
        torch.cuda.current_stream().wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.out = decode_step(model, self.tok, cache, self.pos)

    def __call__(self, tok, pos):
        self.tok.copy_(tok)
        self.pos.copy_(pos)
        self.graph.replay()
        return self.out
