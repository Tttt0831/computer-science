"""同一批数据，存成文本和存成二进制，大小和读取速度差多少。
数据是 FashionMNIST 的测试集：10000 张 28×28 的灰度图，每个像素一个字节（0 到 255）。
运行：python text_vs_binary.py [结果.json]      临时文件写在系统临时目录里，结束时删掉。
"""
import csv
import gzip
import io
import json
import os
import struct
import sys
import tempfile
import time
import zipfile

import numpy as np
from PIL import Image

RAW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..",
                   "02-PyTorch入门到进阶", "data", "FashionMNIST", "raw")


def read_idx(path):
    """IDX 格式：4 字节魔数（第 3 字节是类型，第 4 字节是维数），
    每一维的长度是一个 4 字节大端整数，然后就是数据本身。"""
    with open(path, "rb") as f:
        data = f.read()
    zero, dtype, ndim = struct.unpack(">HBB", data[:4])
    dims = struct.unpack(">" + "I" * ndim, data[4:4 + 4 * ndim])
    body = np.frombuffer(data, np.uint8, offset=4 + 4 * ndim)
    return data[:4 + 4 * ndim], body.reshape(dims)


def ljust(s, n):
    """按显示宽度左对齐：一个汉字占两格。"""
    return s + " " * (n - sum(2 if ord(c) > 0x2E7F else 1 for c in s))


def best_of(fn, n=3):
    """运行 n 次取最快的一次，减少偶然的干扰。"""
    best = float("inf")
    for _ in range(n):
        t = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t)
    return best, out


def main():
    header, images = read_idx(os.path.join(RAW, "t10k-images-idx3-ubyte"))
    _, labels = read_idx(os.path.join(RAW, "t10k-labels-idx1-ubyte"))
    print("1) 原始文件的开头 16 个字节（IDX 格式）")
    print("  ", header.hex(" "))
    print(f"   魔数 00 00 08 03：类型 08 = 无符号字节，03 = 三维；然后三个大端整数 "
          f"{images.shape[0]}、{images.shape[1]}、{images.shape[2]}")

    tmp = tempfile.mkdtemp()
    p = lambda name: os.path.join(tmp, name)
    # 文本：每张图一行，标签加 784 个像素值，用逗号隔开
    with open(p("t10k.csv"), "w", newline="") as f:
        w = csv.writer(f)
        for y, img in zip(labels, images):
            w.writerow([int(y)] + img.ravel().tolist())
    # 二进制：numpy 自己的 .npy（一小段头 + 原样的字节）
    np.save(p("t10k-images.npy"), images)
    np.save(p("t10k-labels.npy"), labels)
    # 图片：每张存成一个 PNG，再打成一个 zip（PNG 已经压缩过，zip 里不再压缩）
    with zipfile.ZipFile(p("t10k-png.zip"), "w", zipfile.ZIP_STORED) as z:
        for i, img in enumerate(images):
            buf = io.BytesIO()
            Image.fromarray(img).save(buf, "PNG")
            z.writestr(f"{i:05d}_{labels[i]}.png", buf.getvalue())
    with open(p("t10k.npy.gz"), "wb") as f:
        f.write(gzip.compress(open(p("t10k-images.npy"), "rb").read()))

    def read_csv():
        with open(p("t10k.csv"), newline="") as f:
            rows = [list(map(int, r)) for r in csv.reader(f)]
        a = np.array(rows, np.uint8)
        return a[:, 1:].reshape(-1, 28, 28)

    def read_png():
        out = np.empty((len(labels), 28, 28), np.uint8)
        with zipfile.ZipFile(p("t10k-png.zip")) as z:
            for i, name in enumerate(sorted(z.namelist())):
                out[i] = np.asarray(Image.open(io.BytesIO(z.read(name))))
        return out

    def read_gz():
        return np.load(io.BytesIO(gzip.decompress(open(p("t10k.npy.gz"), "rb").read())))

    cases = [("CSV 文本", "t10k.csv", read_csv),
             ("PNG 图片（zip）", "t10k-png.zip", read_png),
             (".npy 二进制", "t10k-images.npy", lambda: np.load(p("t10k-images.npy"))),
             (".npy + gzip", "t10k.npy.gz", read_gz)]
    print("\n2) 同样 10000 张图，四种存法")
    print(f"   {ljust('存法', 16)}     大小   读入时间   读回来和原图一样吗")
    res = []
    for name, fn, reader in cases:
        size = os.path.getsize(p(fn))
        t, arr = best_of(reader)
        same = bool(np.array_equal(arr, images))
        print(f"   {ljust(name, 16)}{size / 1e6:>6.2f} MB{t * 1000:>8.0f} ms   {'一样' if same else '不一样'}")
        res.append({"name": name, "bytes": size, "ms": round(t * 1000, 1)})
    print(f"   原始像素一共 {images.size / 1e6:.2f} MB（{images.size} 个字节）")

    print("\n3) 一个像素在 CSV 里占几个字节")
    text = open(p("t10k.csv"), "rb").read()
    n = images.size + len(labels)
    print(f"   CSV 一共 {len(text)} 字节，存了 {n} 个数，平均每个数 {len(text) / n:.2f} 字节")
    print("   （每个数写成 1 到 3 位数字，再加一个逗号或换行）")
    zeros = int((images == 0).sum())
    print(f"   其中值为 0 的像素占 {zeros / images.size:.0%}，在 CSV 里只要“0,”两个字节；"
          f"255 要“255,”四个字节")

    print("\n4) 浮点数：文本要写多少位才能原样读回来")
    rng = np.random.default_rng(0)
    losses = (rng.random(10000) * 2.5).astype(np.float32)
    for fmt in ["%.4f", "%.6f", "%.9g"]:
        s = "\n".join(fmt % x for x in losses)
        back = np.array(s.split(), np.float32)
        print(f"   {fmt:<6} {len(s.encode()) / 1e3:6.1f} KB  读回来完全一样的有 "
              f"{int((back == losses).sum()):>5} / 10000")
    print(f"   float32 二进制 {losses.nbytes / 1e3:.1f} KB，总是完全一样")
    x = losses[0]
    print(f"   例如第一个数：二进制 {x.tobytes().hex(' ')}，%.4f 写成 {'%.4f' % x}，"
          f"%.9g 写成 {'%.9g' % x}")

    for f in os.listdir(tmp):
        os.remove(p(f))
    os.rmdir(tmp)
    if len(sys.argv) > 1:
        json.dump({"cases": res, "raw": int(images.size)}, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False)


if __name__ == "__main__":
    main()
