"""从零写 MinHash 和 LSH：在很多段文字里快速找出“几乎一样”的。
  · 每段文字切成 k 个字一组的片段（shingle），两段文字的相似度 = 片段集合的 Jaccard 系数；
  · MinHash 用 n 个哈希函数，各取集合里的最小哈希值，组成一个“签名”；
    两个签名在某一位上相等的概率，正好等于两个集合的 Jaccard 系数；
  · LSH 把签名切成 b 段、每段 r 位，只要有一段完全相同，就把这两段文字当作候选对。
"""
import re
import zlib

import numpy as np

PRIME = (1 << 61) - 1


def normalize(text):
    return re.sub(r"\s+", " ", text).strip()


def shingles(text, k=5):
    t = normalize(text)
    return {t[i:i + k] for i in range(max(1, len(t) - k + 1))}


def jaccard(a, b):
    return len(a & b) / len(a | b)


class MinHasher:
    def __init__(self, num_perm=128, seed=0):
        rng = np.random.default_rng(seed)
        self.a = rng.integers(1, PRIME, num_perm, dtype=np.uint64)
        self.b = rng.integers(0, PRIME, num_perm, dtype=np.uint64)

    def signature(self, shingle_set):
        # 不能用 Python 自带的 hash()：每次启动 Python 结果都不一样
        x = np.array([zlib.crc32(s.encode("utf-8")) for s in shingle_set],
                     dtype=np.uint64)
        h = (np.outer(x, self.a) + self.b) % PRIME          # 每一列是一个哈希函数
        return h.min(axis=0)


def lsh_candidates(signatures, bands, rows):
    """签名切成 bands 段、每段 rows 位；某一段完全相同的两条，就是候选对。"""
    pairs = set()
    for b in range(bands):
        buckets = {}
        for i, sig in enumerate(signatures):
            key = sig[b * rows:(b + 1) * rows].tobytes()
            buckets.setdefault(key, []).append(i)
        for ids in buckets.values():
            for x in range(len(ids)):
                for y in range(x + 1, len(ids)):
                    pairs.add((ids[x], ids[y]))
    return pairs
