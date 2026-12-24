"""阶段 06 第 2 章：知识蒸馏。
老师：common.py 里的 CNN（14 万个参数）；学生：只有 32 个隐藏单元的 MLP（2.5 万个参数）。
1) 软标签长什么样：老师对一件衬衫的判断，温度 T = 1 和 T = 4；
2) 只有 1000 张图有标签，另外 59000 张没有：让老师给它们打标签，学生跟着老师学；
3) 6 万张图全都有标签时，再加上老师的软标签，还有没有用。
python distill_demo.py                   # 打印结果
python distill_demo.py --json data.json  # 同时把网页可视化用的数据存进文件"""
import json
import sys

import torch
import torch.nn.functional as F
from torch import nn

from common import CLASSES, accuracy, dev, get_cnn, load_fmnist, train_classifier

Xtr, Ytr = load_fmnist(True)
Xte, Yte = load_fmnist(False)
teacher = get_cnn()
with torch.no_grad():
    TL = torch.cat([teacher(Xtr[k:k + 2000]) for k in range(0, len(Xtr), 2000)])   # 老师对训练集的打分


def student():
    return nn.Sequential(nn.Flatten(), nn.Linear(784, 32), nn.ReLU(), nn.Linear(32, 10)).to(dev)


def kd_loss(T, alpha, labels):
    """alpha × 软标签的 KL 散度 × T²  +  (1 − alpha) × 真标签的交叉熵。"""
    def f(m, xb, idx):
        lo = m(xb)
        soft = F.kl_div(F.log_softmax(lo / T, 1), F.softmax(TL[idx] / T, 1), reduction="batchmean") * T * T
        return alpha * soft + (1 - alpha) * (F.cross_entropy(lo, labels[idx]) if alpha < 1 else 0)
    return f


def run(X, Y, epochs, loss_fn=None):
    torch.manual_seed(0)
    return round(accuracy(train_classifier(student(), X, Y, epochs=epochs, loss_fn=loss_fn), Xte, Yte), 4)


n_t = sum(p.numel() for p in teacher.parameters())
n_s = sum(p.numel() for p in student().parameters())
print(f"老师 CNN：{n_t:,} 个参数，测试准确率 {accuracy(teacher, Xte, Yte):.4f}；学生 MLP：{n_s:,} 个参数")

# ---------- 1) 软标签 ----------
k = (Yte == 6).nonzero()[0].item()                                  # 第一件衬衫
with torch.no_grad():
    lo = teacher(Xte[k:k + 1])[0]
soft = {T: (lo / T).softmax(0).tolist() for T in [1, 4]}
order = sorted(range(10), key=lambda i: -soft[1][i])
print(f"\n1) 老师对第 {k} 张测试图（真实类别：衬衫）的判断，前 5 名：")
for T in [1, 4]:
    print(f"   T = {T}：" + "  ".join(f"{CLASSES[i]} {soft[T][i]:.3f}" for i in order[:5]))

# ---------- 2) 少量标签 + 大量无标签数据 ----------
hard = TL.argmax(1)
rows = [["只用 1000 张有标签的图", run(Xtr[:1000], Ytr[:1000], 60)],
        ["6 万张，老师给的硬标签（取最大）", run(Xtr, hard, 5)],
        ["6 万张，老师给的软标签 T = 1", run(Xtr, Ytr, 5, kd_loss(1, 1.0, Ytr))],
        ["6 万张，老师给的软标签 T = 4", run(Xtr, Ytr, 5, kd_loss(4, 1.0, Ytr))],
        ["参考：6 万张全用真标签", run(Xtr, Ytr, 5)]]
print("\n2) 只有 1000 张图有标签时，学生的测试准确率：")
for name, a in rows:
    w = sum(2 if ord(c) > 0x2e80 else 1 for c in name)
    print(f"   {name}{' ' * (36 - w)}{a:.4f}")

# ---------- 3) 标签充足时 ----------
full = [["只用真标签", rows[4][1]],
        ["真标签 + 软标签（T = 4，各占一半）", run(Xtr, Ytr, 5, kd_loss(4, 0.5, Ytr))]]
print("\n3) 6 万张图都有标签时：")
for name, a in full:
    w = sum(2 if ord(c) > 0x2e80 else 1 for c in name)
    print(f"   {name}{' ' * (36 - w)}{a:.4f}")

out = dict(n_t=n_t, n_s=n_s, k=k, logits=[round(v, 3) for v in lo.tolist()], soft={str(T): [round(v, 4) for v in p] for T, p in soft.items()}, rows=rows, full=full)
if "--json" in sys.argv:
    with open(sys.argv[sys.argv.index("--json") + 1], "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
