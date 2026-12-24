"""阶段 06 第 2 章：训练后量化（PTQ）阶段 04 的小 GPT。
1) 只量化权重（量化后马上还原成浮点数参与计算，“模拟量化”）：不同位数和粒度下，验证损失变了多少；
2) 同样的设置下，贪心生成的文字；
3) 真正的 INT8：PyTorch 的动态量化在 CPU 上跑，文件大小、速度和损失。
python ptq_gpt.py                   # 打印结果
python ptq_gpt.py --json data.json  # 同时把网页可视化用的数据存进文件"""
import copy
import io
import json
import sys
import warnings

import torch
from torch import nn

from common import MB, cpu_time, dev, get_gpt, gpt_val_loss, quant_sym

model, chars, stoi, val = get_gpt()
targets = [m for b in model.blocks for m in b.modules() if isinstance(m, nn.Linear)]   # 16 个线性层
n_w = sum(m.weight.numel() for m in targets)
n_all = sum(p.numel() for p in model.parameters())
print(f"（模型共 {n_all:,} 个参数，其中 4 个 Transformer 块里 16 个线性层的权重 {n_w:,} 个，"
      f"\n  量化的是这一部分；词元嵌入、位置嵌入、LayerNorm 和偏置保持 FP32）")


def quantized(bits, **kw):
    m = copy.deepcopy(model)
    with torch.no_grad():
        for lin in [x for b in m.blocks for x in b.modules() if isinstance(x, nn.Linear)]:
            if bits == 16:
                lin.weight.copy_(lin.weight.to(torch.bfloat16).float())
            else:
                lin.weight.copy_(quant_sym(lin.weight, bits, **kw))
    return m


configs = [("FP32（原样）", 32, {}, 0), ("BF16", 16, {}, 0),
           ("INT8 每行一个系数", 8, {"dim": 1}, 1), ("INT4 整个矩阵一个系数", 4, {}, 0),
           ("INT4 每行一个系数", 4, {"dim": 1}, 1), ("INT4 每 32 个一个系数", 4, {"group": 32}, 32),
           ("INT3 每 32 个一个系数", 3, {"group": 32}, 32), ("INT2 每 32 个一个系数", 2, {"group": 32}, 32)]
base = gpt_val_loss(model, val)
rows, models = [], {}
print("\n1) 只量化权重，固定的 20 个验证批次上的损失：")
print("   做法                      权重 MB   验证损失    变化")
for name, bits, kw, g in configs:
    m = model if bits == 32 else quantized(bits, **kw)
    loss = gpt_val_loss(m, val)
    n_scale = 0 if g == 0 else (sum(x.weight.shape[0] for x in targets) if g == 1 else n_w // g)
    size = (n_w * bits + n_scale * 16) / 8 / MB                    # 系数按 FP16 存
    d = round(loss - base, 4) + 0.0                                # + 0.0：不显示 -0.0000
    rows.append([name, bits, round(size, 2), round(loss, 4), d])
    models[name] = m
    w = sum(2 if ord(c) > 0x2e80 else 1 for c in name)
    print(f"   {name}{' ' * (24 - w)}{size:7.2f}  {loss:9.4f}  {d:+7.4f}")

enc = lambda s: torch.tensor([[stoi[c] for c in s]], device=dev)
prompt = "页表把虚拟地址"
print(f"\n2) 从“{prompt}”开始贪心生成 20 个字符：")
gens = []
for name in ["FP32（原样）", "INT4 整个矩阵一个系数", "INT4 每 32 个一个系数", "INT2 每 32 个一个系数"]:
    idx = enc(prompt)
    with torch.no_grad():
        for _ in range(20):
            nxt = models[name](idx[:, -128:])[0][:, -1].argmax(-1, keepdim=True)
            idx = torch.cat([idx, nxt], 1)
    text = "".join(chars[i] for i in idx[0].tolist()).replace("\n", "⏎")
    gens.append([name, text])
    w = sum(2 if ord(c) > 0x2e80 else 1 for c in name)
    print(f"   {name}{' ' * (24 - w)}{text}")

# ---------- 3) 真正的 INT8：动态量化（CPU） ----------
warnings.filterwarnings("ignore")
cpu = copy.deepcopy(model).cpu().eval()
q8 = torch.ao.quantization.quantize_dynamic(copy.deepcopy(cpu), {nn.Linear}, dtype=torch.qint8)


def file_mb(m):
    buf = io.BytesIO()
    torch.save(m.state_dict(), buf)
    return len(buf.getvalue()) / MB


x = val[:8 * 128].view(8, 128)
t32 = cpu_time(lambda: cpu(x), n=20)
t8 = cpu_time(lambda: q8(x), n=20)
l32 = gpt_val_loss(cpu, val, n_batches=5, device="cpu")
l8 = gpt_val_loss(q8, val, n_batches=5, device="cpu")
print("\n3) torch.ao.quantization.quantize_dynamic：")
print("   线性层的权重存成 INT8，计算时把激活值临时量化（CPU 上运行；只用 5 个验证批次）")
print("   模型        文件 MB   前向 ms（8 × 128）   验证损失")
print(f"   FP32      {file_mb(cpu):8.2f}  {t32:16.1f}  {l32:12.4f}")
print(f"   动态 INT8  {file_mb(q8):8.2f}  {t8:16.1f}  {l8:12.4f}")

out = dict(n_all=n_all, n_w=n_w, base=round(base, 4), rows=rows, gens=gens, prompt=prompt,
           dyn=[[round(file_mb(cpu), 2), round(t32, 1), round(l32, 4)], [round(file_mb(q8), 2), round(t8, 1), round(l8, 4)]])
if "--json" in sys.argv:
    with open(sys.argv[sys.argv.index("--json") + 1], "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
