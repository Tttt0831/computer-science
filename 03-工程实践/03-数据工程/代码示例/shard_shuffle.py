"""大数据集：分片、打乱和内存映射。
数据是按类别排好序的 FashionMNIST 训练集（像很多真实数据一样，按来源或时间成批收集），
切成 60 个分片，每片 1000 张。比较几种读法：一个批次里有几种类别、训练一轮后的准确率。
运行：python shard_shuffle.py [结果.json]      分片写在系统临时目录里，结束时删掉。
"""
import json
import os
import sys
import tempfile
import time

import numpy as np
import torch
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "..", "..", "..", "02-PyTorch入门到进阶", "data", "FashionMNIST", "raw")
SHARD, BATCH = 1000, 64


def idx(name):
    data = open(os.path.join(RAW, name), "rb").read()
    ndim = data[3]
    return np.frombuffer(data, np.uint8, offset=4 + 4 * ndim)


def write_shards(images, labels, d):
    paths = []
    for k in range(0, len(labels), SHARD):
        p = os.path.join(d, f"shard-{k // SHARD:03d}.npz")
        np.savez(p, x=images[k:k + SHARD], y=labels[k:k + SHARD])
        paths.append(p)
    return paths


def read_shards(paths):
    """一个分片一个分片地顺序读，每次只把一个分片放进内存。"""
    for p in paths:
        z = np.load(p)
        x, y = z["x"], z["y"]
        for i in range(len(y)):
            yield x[i], y[i]


def buffer_shuffle(stream, size, rng):
    """打乱缓冲区：先攒满 size 个；之后每来一个新的，就从缓冲区里随机换出一个。"""
    buf = []
    for item in stream:
        if len(buf) < size:
            buf.append(item)
            continue
        i = rng.integers(size)
        yield buf[i]
        buf[i] = item
    rng.shuffle(buf)
    yield from buf


def batches(stream):
    xs, ys = [], []
    for x, y in stream:
        xs.append(x)
        ys.append(y)
        if len(ys) == BATCH:
            yield np.stack(xs), np.array(ys)
            xs, ys = [], []


def train_one_epoch(batch_iter, test_x, test_y):
    torch.set_num_threads(1)               # 网络很小，单线程反而最快
    torch.manual_seed(0)
    model = nn.Sequential(nn.Flatten(), nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    kinds = []
    for xb, yb in batch_iter:
        kinds.append(len(set(yb.tolist())))
        x = torch.from_numpy(xb).float() / 255
        loss = nn.functional.cross_entropy(model(x), torch.from_numpy(yb).long())
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        pred = model(torch.tensor(test_x).float() / 255).argmax(1).numpy()
    return float(np.mean(kinds)), float((pred == test_y).mean())


def main():
    images = idx("train-images-idx3-ubyte").reshape(-1, 28, 28)
    labels = idx("train-labels-idx1-ubyte")
    order = np.argsort(labels, kind="stable")          # 按类别排好序
    images, labels = images[order], labels[order]
    test_x = idx("t10k-images-idx3-ubyte").reshape(-1, 28, 28)
    test_y = idx("t10k-labels-idx1-ubyte")
    d = tempfile.mkdtemp()
    paths = write_shards(images, labels, d)
    print(f"1) {len(labels)} 张图按类别排好序，切成 {len(paths)} 个分片，每片 {SHARD} 张")
    print(f"   第 0 片的类别：{sorted(set(np.load(paths[0])['y'].tolist()))}，"
          f"第 59 片的类别：{sorted(set(np.load(paths[59])['y'].tolist()))}")

    def shuffled_paths(seed):
        return [paths[i] for i in np.random.default_rng(seed).permutation(len(paths))]

    def buffered(size):
        rng = np.random.default_rng(0)
        return buffer_shuffle(read_shards(shuffled_paths(0)), size, rng)

    def global_order():
        perm = np.random.default_rng(0).permutation(len(labels))
        for i in perm:
            yield images[i], labels[i]

    plans = [
        ("顺序读", lambda: read_shards(paths)),
        ("打乱分片顺序", lambda: read_shards(shuffled_paths(0))),
        ("分片打乱 + 缓冲 1000", lambda: buffered(1000)),
        ("分片打乱 + 缓冲 5000", lambda: buffered(5000)),
        ("分片打乱 + 缓冲 20000", lambda: buffered(20000)),
        ("全局打乱", global_order),
    ]
    print(f"\n2) 每种读法训练一轮（同一个 784-128-10 的网络，同样的初始化，批大小 {BATCH}）")
    print("   读法" + " " * 20 + "每批几种类别  测试准确率")
    res = []
    for name, make in plans:
        kinds, acc = train_one_epoch(batches(make()), test_x, test_y)
        w = sum(2 if ord(c) > 0x2E7F else 1 for c in name)
        print(f"   {name}{' ' * (24 - w)}{kinds:12.2f}{acc:12.1%}")
        res.append({"name": name, "kinds": round(kinds, 2), "acc": round(acc, 4)})

    print("\n3) 内存映射：不把整个文件读进内存，用到哪一块才读哪一块")
    big = os.path.join(d, "train.npy")
    np.save(big, images)
    t = time.perf_counter()
    full = np.load(big)
    t_full = time.perf_counter() - t
    t = time.perf_counter()
    mm = np.load(big, mmap_mode="r")
    t_open = time.perf_counter() - t
    pick = np.random.default_rng(1).choice(len(labels), 1000, replace=False)
    t = time.perf_counter()
    got = np.stack([mm[i] for i in pick])
    t_pick = time.perf_counter() - t
    print(f"   np.load 整个读入 {full.nbytes / 1e6:.1f} MB：{t_full * 1000:.1f} ms")
    print(f"   mmap_mode='r' 打开：{t_open * 1000:.2f} ms；随机取 1000 张：{t_pick * 1000:.1f} ms，"
          f"内容一样：{bool(np.array_equal(got, full[pick]))}")
    print(f"   mm 的类型是 {type(mm).__name__}，形状 {mm.shape}，但只读了取到的那些页")
    del mm, full

    for f in os.listdir(d):
        os.remove(os.path.join(d, f))
    os.rmdir(d)
    if len(sys.argv) > 1:
        json.dump(res, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False)


if __name__ == "__main__":
    main()
