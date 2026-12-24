"""标注质量：用交叉验证的预测，找出可能标错的样本。
先故意把 FashionMNIST 训练集里 5% 的标签改错（知道答案，才能检验方法），再看：
  · 模型对“给定标签”的置信度最低的那些样本里，有多少正是被改错的；
  · 标签错了对测试准确率有多大影响，去掉可疑样本能挽回多少；
  · 没被改过、却被模型强烈怀疑的样本——它们可能是数据集原本就标错或者有歧义的。
运行：python label_noise.py [结果.json]
"""
import base64
import json
import os
import sys

import numpy as np
import torch
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "..", "..", "..", "02-PyTorch入门到进阶", "data", "FashionMNIST", "raw")
NAMES = ["T恤", "裤子", "套衫", "连衣裙", "外套", "凉鞋", "衬衫", "运动鞋", "包", "短靴"]


def idx(name):
    data = open(os.path.join(RAW, name), "rb").read()
    return np.frombuffer(data, np.uint8, offset=4 + 4 * data[3])


def train(x, y, epochs=4, seed=0):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 10))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for b in torch.randperm(len(y), generator=gen).split(128):
            loss = nn.functional.cross_entropy(model(x[b]), y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


def predict(model, x):
    with torch.no_grad():
        return torch.softmax(model(x), 1).numpy()


def main():
    torch.set_num_threads(4)
    x = torch.tensor(idx("train-images-idx3-ubyte").reshape(-1, 784),
                     dtype=torch.float32) / 255
    clean = idx("train-labels-idx1-ubyte").astype(np.int64)
    tx = torch.tensor(idx("t10k-images-idx3-ubyte").reshape(-1, 784),
                      dtype=torch.float32) / 255
    ty = idx("t10k-labels-idx1-ubyte").astype(np.int64)
    n = len(clean)

    rng = np.random.default_rng(0)
    flipped = rng.choice(n, n // 20, replace=False)              # 改错 5%
    noisy = clean.copy()
    noisy[flipped] = (clean[flipped] + rng.integers(1, 10, len(flipped))) % 10
    is_flip = np.zeros(n, bool)
    is_flip[flipped] = True
    print(f"1) 把 {len(flipped)} 个标签（5%）随机改成别的类别")

    # 5 折交叉验证：每个样本的预测都来自没见过它的模型
    prob = np.zeros((n, 10))
    folds = np.array_split(rng.permutation(n), 5)
    for k, test_idx in enumerate(folds):
        train_idx = np.setdiff1d(np.arange(n), test_idx)
        m = train(x[train_idx], torch.tensor(noisy[train_idx]), seed=k)
        prob[test_idx] = predict(m, x[test_idx])
    self_conf = prob[np.arange(n), noisy]          # 模型认为“给定标签是对的”的概率
    order = np.argsort(self_conf)
    print("\n2) 按“对给定标签的置信度”从低到高排，前 K 个里有多少是被改错的")
    curve = []
    for K in [500, 1000, 2000, 3000, 4000, 6000]:
        hit = int(is_flip[order[:K]].sum())
        print(f"   前 {K:>4} 个：{hit:>4} 个是改错的，准确率 {hit / K:5.1%}，"
              f"找回了 {hit / len(flipped):5.1%}")
    for K in range(100, 8001, 100):
        hit = int(is_flip[order[:K]].sum())
        curve.append([K, hit])

    print("\n3) 训练集的标签质量对测试准确率的影响（同样的网络，训练 4 轮）")
    tyt = torch.tensor(ty)
    acc = lambda m: float((predict(m, tx).argmax(1) == ty).mean())
    keep = np.setdiff1d(np.arange(n), order[:3000])
    res = {"干净的标签": acc(train(x, torch.tensor(clean))),
           "5% 改错": acc(train(x, torch.tensor(noisy))),
           "5% 改错，去掉最可疑的 3000 个": acc(train(x[keep], torch.tensor(noisy[keep])))}
    for k, v in res.items():
        print(f"   {k}：{v:.1%}")
    # 系统性的错误：标注员把一部分衬衫当成了 T 恤
    rng2 = np.random.default_rng(1)
    shirts = np.flatnonzero(clean == 6)
    sys_noisy = clean.copy()
    moved = rng2.choice(shirts, int(len(shirts) * 0.4), replace=False)
    sys_noisy[moved] = 0
    m = train(x, torch.tensor(sys_noisy))
    pred = predict(m, tx).argmax(1)
    m0 = train(x, torch.tensor(clean))
    pred0 = predict(m0, tx).argmax(1)
    rec = lambda p: float((p[ty == 6] == 6).mean())
    res["40% 的衬衫标成 T恤"] = float((pred == ty).mean())
    print(f"   40% 的衬衫标成 T恤：{res['40% 的衬衫标成 T恤']:.1%}"
          f"（衬衫的召回率 {rec(pred0):.0%} → {rec(pred):.0%}）")
    res["衬衫召回"] = [rec(pred0), rec(pred)]

    print("\n4) 没被改过、却被强烈怀疑的样本（数据集原本的标签）")
    sus = [i for i in order if not is_flip[i]][:24]
    for i in sus[:6]:
        print(f"   #{i:<5} 标的是 {NAMES[clean[i]]}，模型认为是 {NAMES[prob[i].argmax()]}"
              f"（{prob[i].max():.0%}），对标签的置信度 {self_conf[i]:.3f}")

    if len(sys.argv) > 1:
        imgs = idx("train-images-idx3-ubyte").reshape(-1, 784)
        thumbs = [{"i": int(i), "label": int(clean[i]), "pred": int(prob[i].argmax()),
                   "p": round(float(prob[i].max()), 3), "self": round(float(self_conf[i]), 4),
                   "px": base64.b64encode(imgs[i].tobytes()).decode()} for i in sus]
        out = {"flipped": len(flipped), "curve": curve, "acc": res, "thumbs": thumbs}
        json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False)


if __name__ == "__main__":
    main()
