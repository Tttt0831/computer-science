"""标准库里的三种压缩算法、不同级别：压缩率和速度。
三份数据：段落 JSONL（文本）、FashionMNIST 测试集的像素（图片）、float32 随机数（像模型权重）。
运行：python compress_bench.py [结果.json]
"""
import bz2
import json
import lzma
import os
import sys
import time
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "..", "..", "..", "02-PyTorch入门到进阶", "data", "FashionMNIST", "raw")

ALGOS = [
    ("zlib-1", lambda b: zlib.compress(b, 1), zlib.decompress),
    ("zlib-6", lambda b: zlib.compress(b, 6), zlib.decompress),
    ("zlib-9", lambda b: zlib.compress(b, 9), zlib.decompress),
    ("bz2-9", lambda b: bz2.compress(b, 9), bz2.decompress),
    ("lzma-1", lambda b: lzma.compress(b, preset=1), lzma.decompress),
    ("lzma-6", lambda b: lzma.compress(b, preset=6), lzma.decompress),
]


def best_of(fn, arg, n=3):
    best = float("inf")
    for _ in range(n):
        t = time.perf_counter()
        out = fn(arg)
        best = min(best, time.perf_counter() - t)
    return best, out


def main():
    data = {
        "文本": open(os.path.join(HERE, "data", "paragraphs.jsonl"), "rb").read(),
        "图片": open(os.path.join(RAW, "t10k-images-idx3-ubyte"), "rb").read()[16:],
        "权重": np.random.default_rng(0).normal(0, 0.02, 2_000_000).astype(np.float32).tobytes(),
    }
    res = []
    for k, (kind, raw) in enumerate(data.items(), 1):
        print(f"{k}) {kind}：{len(raw) / 1e6:.2f} MB")
        print("   算法      压缩后    压缩率   压缩速度    解压速度")
        for name, comp, decomp in ALGOS:
            tc, packed = best_of(comp, raw)
            td, back = best_of(decomp, packed)
            assert back == raw
            mb = len(raw) / 1e6
            r = {"data": kind, "algo": name, "ratio": round(len(raw) / len(packed), 3),
                 "comp": round(mb / tc, 1), "decomp": round(mb / td, 1), "size": len(packed)}
            res.append(r)
            print(f"   {name:<8}{len(packed) / 1e6:6.2f} MB {r['ratio']:7.2f} 倍"
                  f"{r['comp']:7.1f} MB/s{r['decomp']:8.1f} MB/s")
        print()
    if len(sys.argv) > 1:
        json.dump(res, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False)


if __name__ == "__main__":
    main()
