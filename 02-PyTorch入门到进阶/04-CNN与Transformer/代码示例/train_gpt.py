"""阶段 04 第 3 章：在课程正文上训练字符级小 GPT。
python train_gpt.py            # 训练并保存 tiny_gpt.pt（验证损失最低的那一步）
python train_gpt.py --no-pos   # 对照：去掉位置嵌入，其他完全相同"""
import argparse
import json
import math
import time
from pathlib import Path

import torch

from corpus import load_corpus
from gpt import GPT

ap = argparse.ArgumentParser()
ap.add_argument("--no-pos", action="store_true")
ap.add_argument("--steps", type=int, default=3000)
ap.add_argument("--json", action="store_true")
args = ap.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)
text = load_corpus()
chars = sorted(set(text))
stoi = {c: i for i, c in enumerate(chars)}
data = torch.tensor([stoi[c] for c in text])
chunks = data.split(500)                                   # 每 500 个字符一段，每 10 段取 1 段作验证集
train = torch.cat([c for i, c in enumerate(chunks) if i % 10 != 9])
val = torch.cat(chunks[9::10])
n = len(train)
B, T = 32, 128
g = torch.Generator().manual_seed(0)


def batch(split, gen=g):
    d = train if split == "train" else val
    ix = torch.randint(len(d) - T - 1, (B,), generator=gen)
    x = torch.stack([d[i:i + T] for i in ix])
    y = torch.stack([d[i + 1:i + T + 1] for i in ix])      # 目标就是输入右移一位
    return x.to(dev), y.to(dev)


model = GPT(len(chars), T=T, pos=not args.no_pos).to(dev)
n_params = sum(p.numel() for p in model.parameters())
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.95), weight_decay=0.1)
warm, lr_max, lr_min = 100, 1e-3, 1e-4
lr_at = lambda s: lr_max * s / warm if s < warm else lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(math.pi * (s - warm) / (args.steps - warm)))


@torch.no_grad()
def evaluate():
    model.eval()
    ge = torch.Generator().manual_seed(1)                  # 每次评估用同样的 20 个批次
    out = {s: sum(model(*batch(s, ge))[1].item() for _ in range(20)) / 20 for s in ("train", "val")}
    model.train()
    return out


def sample(prompt="内存", n=40):
    model.eval()
    gs = torch.Generator(device=dev).manual_seed(0)
    idx = torch.tensor([[stoi[c] for c in prompt]], device=dev)
    s = "".join(chars[i] for i in model.generate(idx, n, temperature=0.8, generator=gs)[0].tolist())
    model.train()
    return s.replace("\n", "⏎")


print(f"语料 {len(text):,} 字符（训练 {n:,}，验证 {len(data) - n:,}），词表 {len(chars)}，参数 {n_params:,}"
      f"{'，无位置嵌入' if args.no_pos else ''}")
print(f"初始损失应接近 ln({len(chars)}) = {math.log(len(chars)):.3f}")
log, samples, best = [], {}, (1e9, 0)
t0 = time.time()
for step in range(args.steps + 1):
    if step % 100 == 0:
        ev = evaluate()
        log.append([step, round(ev["train"], 4), round(ev["val"], 4)])
        if ev["val"] < best[0]:
            best = (ev["val"], step)
            if not args.no_pos:
                torch.save({"model": model.state_dict(), "cfg": model.cfg, "chars": chars}, Path(__file__).with_name("tiny_gpt.pt"))
        if not args.no_pos:
            samples[step] = sample()                       # 每 100 步用同样的随机种子生成一段
        if step % 500 == 0:
            print(f"步 {step:4d}  训练 {ev['train']:.3f}  验证 {ev['val']:.3f}  {time.time() - t0:5.1f}s")
    if step == args.steps:
        break
    for gr in opt.param_groups:
        gr["lr"] = lr_at(step)
    x, y = batch("train")
    loss = model(x, y)[1]
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()

print(f"验证损失最低：{best[0]:.3f}（第 {best[1]} 步）；用时 {time.time() - t0:.0f} 秒")
for s in sorted({0, 100, 300, best[1], args.steps} & set(samples)):
    print(f"第 {s:4d} 步：{samples[s]}")
if args.json:
    print(json.dumps({"log": log, "samples": samples}, ensure_ascii=False))
