"""阶段 04 第 3 章：用训练好的小 GPT 生成文字（先运行 train_gpt.py 得到 tiny_gpt.pt）。
1) 下一个字符的概率分布，以及温度怎样改变它；
2) 不同温度、top-k 和贪心解码生成的文字。"""
import json
import sys
from pathlib import Path

import torch

from gpt import GPT

dev = "cuda" if torch.cuda.is_available() else "cpu"
ck = torch.load(Path(__file__).with_name("tiny_gpt.pt"), map_location=dev)
chars = ck["chars"]
stoi = {c: i for i, c in enumerate(chars)}
model = GPT(**ck["cfg"]).to(dev).eval()
model.load_state_dict(ck["model"])
enc = lambda s: torch.tensor([[stoi[c] for c in s]], device=dev)
dec = lambda ids: "".join(chars[i] for i in ids).replace("\n", "⏎")

prompts = ["用户态和内", "页表把虚拟地址"]
dists = {}
print("1) 下一个字符的概率（前 5 名）和熵：")
for prompt in prompts:
    with torch.no_grad():
        logits = model(enc(prompt))[0][0, -1]              # 最后一个位置的打分，形状 (V,)
    dists[prompt] = logits
    print(f"   “{prompt}”之后：")
    for T in [0.5, 1.0, 2.0]:
        p = (logits / T).softmax(-1)
        ent = -(p * p.clamp_min(1e-12).log()).sum().item()
        top = p.topk(5)
        print(f"     T={T}：" + "  ".join(f"{dec([i])}:{v:.3f}" for v, i in zip(top.values.tolist(), top.indices.tolist()))
              + f"  熵 {ent:.2f}")

print("\n2) 从“内存”开始生成 36 个字符（每种设置用同一个随机种子）：")
settings = [("贪心（每步取最大）", None, None), ("T=0.5", 0.5, None), ("T=0.8", 0.8, None),
            ("T=1.0", 1.0, None), ("T=1.5", 1.5, None), ("T=1.0, top-k=5", 1.0, 5)]
for name, T, k in settings:
    if T is None:                                          # 贪心：温度趋于 0 的极限
        idx = enc("内存")
        with torch.no_grad():
            for _ in range(36):
                idx = torch.cat([idx, model(idx[:, -model.T:])[0][:, -1].argmax(-1, keepdim=True)], 1)
    else:
        g = torch.Generator(device=dev).manual_seed(0)
        idx = model.generate(enc("内存"), 36, temperature=T, top_k=k, generator=g)
    print(f"   {name}：{dec(idx[0].tolist())}")

if "--json" in sys.argv:
    print(json.dumps({"logits": {k: [round(v, 3) for v in l.tolist()] for k, l in dists.items()}, "chars": "".join(chars)}, ensure_ascii=False))
