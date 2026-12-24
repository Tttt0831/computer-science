"""数据：按清单读入、校验；按章或随机划分；在训练集内部按章分折。"""
import hashlib
import json
import os
import random


def load(manifest_path):
    """读清单 data.json，找到数据文件，核对哈希和行数，不对就拒绝训练。"""
    with open(manifest_path, encoding="utf-8") as f:
        man = json.load(f)
    here = os.path.dirname(manifest_path)
    path = os.path.normpath(os.path.join(here, man["path"]))
    with open(path, "rb") as f:
        raw = f.read()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != man["sha256"]:
        raise SystemExit(f"数据和清单对不上：清单记的是 {man['sha256'][:12]}，"
                         f"文件实际是 {digest[:12]}")
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines()]
    if len(rows) != man["rows"]:
        raise SystemExit(f"清单说有 {man['rows']} 行，文件里有 {len(rows)} 行")
    return rows, digest


def bucket(key, seed):
    """稳定的哈希：同样的 key 和 seed，在哪台机器上都得到同一个 0 到 1 之间的数。"""
    h = hashlib.sha256(f"{seed}:{key}".encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big") / 2 ** 64


def split(rows, how, seed, test_ratio=0.2):
    """random：逐段随机分。chapter：每门课挑一整章做测试，同一章不会拆到两边。"""
    if how == "random":
        rows = rows[:]
        random.Random(seed).shuffle(rows)
        cut = int(len(rows) * (1 - test_ratio))
        return rows[:cut], rows[cut:]
    chapters = {}
    for r in rows:
        chapters.setdefault(r["course"], set()).add(r["chapter"])
    test_ch = {c: min(chs, key=lambda ch: bucket(f"{c}#{ch}", seed))
               for c, chs in chapters.items()}
    train = [r for r in rows if r["chapter"] != test_ch[r["course"]]]
    test = [r for r in rows if r["chapter"] == test_ch[r["course"]]]
    return train, test


def folds(rows, k, seed):
    """在训练集内部按章做 k 折交叉验证：每门课的章按哈希排好，轮流分进 k 折。
    返回 k 个 (训练, 验证)；每一折的验证集都是若干整章，测试集一段也不碰。"""
    chapters = {}
    for r in rows:
        chapters.setdefault(r["course"], set()).add(r["chapter"])
    fold = {}
    for c, chs in chapters.items():
        order = sorted(chs, key=lambda ch: bucket(f"{c}#{ch}#cv", seed))
        for i, ch in enumerate(order):
            fold[c, ch] = i % k
    key = lambda r: fold[r["course"], r["chapter"]]
    return [([r for r in rows if key(r) != f], [r for r in rows if key(r) == f])
            for f in range(k)]
