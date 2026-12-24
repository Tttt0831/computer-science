"""阶段 06 第 2 章：训练后量化（PTQ）和量化感知训练（QAT）。
FashionMNIST 上的 MLP（784 → 256 → 128 → 10），权重按行对称量化到 8、4、3、2 位：
  - PTQ：训练完直接量化；
  - 对照：用 FP32 多训练 2 轮，再量化（和 QAT 花同样多的训练）；
  - QAT：前向时用量化后的权重，反向时假装量化不存在（直通估计），再训练 2 轮。
python qat_demo.py                   # 打印结果
python qat_demo.py --json data.json  # 同时把网页可视化用的数据存进文件"""
import copy
import json
import sys

import torch
import torch.nn.functional as F
from torch import nn

from common import accuracy, dev, load_fmnist, quant_sym, train_classifier

Xtr, Ytr = load_fmnist(True)
Xte, Yte = load_fmnist(False)


class QLinear(nn.Linear):
    """前向用量化后的权重；bits=None 时就是普通的线性层。"""
    bits = None

    def forward(self, x):
        w = self.weight
        if self.bits:
            wq = quant_sym(w, self.bits, dim=1)
            w = w + (wq - w).detach()  # 直通估计：前向用 wq，梯度原样传给 w
        return F.linear(x, w, self.bias)


def mlp():
    return nn.Sequential(nn.Flatten(), QLinear(784, 256), nn.ReLU(), QLinear(256, 128), nn.ReLU(), QLinear(128, 10)).to(dev)


def set_bits(m, b):
    for x in m.modules():
        if isinstance(x, QLinear):
            x.bits = b
    return m


base = train_classifier(mlp(), Xtr, Ytr, epochs=5)
more = train_classifier(copy.deepcopy(base), Xtr, Ytr, epochs=2, lr=5e-4, seed=1)
acc0 = accuracy(base, Xte, Yte)
print(f"1) FP32 训练 5 轮：测试准确率 {acc0:.4f}；再多训练 2 轮：{accuracy(more, Xte, Yte):.4f}")
print("\n2) 权重量化到不同位数（每行一个缩放系数）后的测试准确率：")
print("   位数     PTQ   多训 2 轮再 PTQ    QAT 2 轮")
rows = []
for b in [8, 4, 3, 2]:
    ptq = accuracy(set_bits(copy.deepcopy(base), b), Xte, Yte)
    ptq2 = accuracy(set_bits(copy.deepcopy(more), b), Xte, Yte)
    qat = train_classifier(set_bits(copy.deepcopy(base), b), Xtr, Ytr, epochs=2, lr=5e-4, seed=1)
    a = accuracy(qat, Xte, Yte)
    rows.append([b, round(ptq, 4), round(ptq2, 4), round(a, 4)])
    print(f"   {b:3d}   {ptq:7.4f}  {ptq2:15.4f}  {a:10.4f}")
    if b == 2:
        q2 = qat

# 网页用：第一层权重除以本行缩放系数以后的分布（2 位时整数只有 -1、0、1）
def ratio_hist(m):
    w = m[1].weight.detach()
    s = w.abs().amax(1, keepdim=True)          # 2 位：qmax = 1，s = max|w|
    return [int(v) for v in torch.histc(w / s, bins=40, min=-1, max=1).tolist()]


out = dict(acc0=round(acc0, 4), more=round(accuracy(more, Xte, Yte), 4), rows=rows,
           hist_base=ratio_hist(base), hist_qat=ratio_hist(q2))
if "--json" in sys.argv:
    with open(sys.argv[sys.argv.index("--json") + 1], "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
