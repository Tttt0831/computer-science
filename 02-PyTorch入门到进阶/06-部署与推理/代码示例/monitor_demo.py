"""阶段 06 第 1 章：上线以后，输入悄悄变了怎么办。
线上拿不到标签，算不了准确率。能看的只有输入和模型自己的输出。
把测试集做几种变换（变暗、加噪声、旋转、平移、反色），看准确率和几个不需要标签的指标怎样一起变化。
python monitor_demo.py                   # 打印结果
python monitor_demo.py --json data.json  # 同时把网页可视化用的数据存进文件"""
import json
import sys

import torch
import torchvision.transforms.functional as TF

from common import MEAN, STD, get_cnn, load_fmnist

model = get_cnn()
raw, Y = load_fmnist(False, normalize=False)             # 0~1 的原始像素
g = torch.Generator(device=raw.device).manual_seed(0)

shifts = [
    ("原样", raw),
    ("亮度 × 0.6", raw * 0.6),
    ("加噪声 σ = 0.2", (raw + 0.2 * torch.randn(raw.shape, generator=g, device=raw.device)).clamp(0, 1)),
    ("旋转 20°", TF.rotate(raw, 20)),
    ("右移 4 像素", TF.affine(raw, angle=0, translate=[4, 0], scale=1, shear=[0.0])),
    ("反色 1 − x", 1 - raw),
]


@torch.no_grad()
def probs(x):
    return torch.cat([model((x[k:k + 1000] - MEAN) / STD).softmax(1) for k in range(0, len(x), 1000)])


p0 = probs(raw)
hist0 = torch.bincount(p0.argmax(1), minlength=10).float() / len(p0)
rows, hists, imgs = [], {}, {}  # imgs：第 0 张测试图变换后的像素、预测和置信度
print("1) 测试集做不同的变换：准确率要用标签，后面四列不用")
print("   输入            准确率   平均像素   平均置信度   置信度<0.6   预测分布偏移")
for name, x in shifts:
    p = probs(x)
    pred = p.argmax(1)
    acc = (pred == Y).float().mean().item()
    conf = p.max(1).values
    hist = torch.bincount(pred, minlength=10).float() / len(pred)
    tv = 0.5 * (hist - hist0).abs().sum().item()          # 总变差距离：两个分布差了多少（0~1）
    row = [name, round(acc, 3), round(x.mean().item(), 3), round(conf.mean().item(), 3),
           round((conf < 0.6).float().mean().item(), 3), round(tv, 3)]
    rows.append(row)
    hists[name] = [round(v, 4) for v in hist.tolist()]
    imgs[name] = [x[0, 0].mul(255).round().int().flatten().tolist(), pred[0].item(), round(conf[0].item(), 3)]
    w = sum(2 if ord(c) > 0x2e80 else 1 for c in name)
    print(f"   {name}{' ' * (16 - w)}{row[1]:6.3f}  {row[2]:9.3f}  {row[3]:11.3f}  {row[4]:11.3f}  {row[5]:13.3f}")

ca = [r[1] for r in rows]
cc = [r[3] for r in rows]
mean = lambda v: sum(v) / len(v)
cov = sum((a - mean(ca)) * (c - mean(cc)) for a, c in zip(ca, cc))
r = cov / (sum((a - mean(ca)) ** 2 for a in ca) * sum((c - mean(cc)) ** 2 for c in cc)) ** 0.5
print(f"\n2) 6 种输入上，平均置信度和准确率的相关系数：{r:.2f}")
print("   置信度会跟着准确率一起掉，但它本身不是准确率：模型可能很自信地错")

if "--json" in sys.argv:
    with open(sys.argv[sys.argv.index("--json") + 1], "w", encoding="utf-8") as f:
        json.dump({"rows": rows, "hists": hists, "imgs": imgs, "label": Y[0].item(), "r": round(r, 2)}, f, ensure_ascii=False)
