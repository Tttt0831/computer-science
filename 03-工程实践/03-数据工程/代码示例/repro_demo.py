"""可复现的数据处理：固定了随机种子，结果为什么还会变？
运行：python repro_demo.py [结果.json]
"""
import hashlib
import json
import os
import platform
import subprocess
import sys

import numpy as np

import split

HERE = os.path.dirname(os.path.abspath(__file__))

# 在子进程里运行：每个新的 Python 进程，字符串的 hash() 都不一样
CHILD = r'''
import json, random, sys
rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]
chapters = list({f"{r['course']}#{r['chapter']}" for r in rows})   # 集合 → 列表
random.seed(0)
random.shuffle(chapters)
test = sorted(chapters[:8])
print(hash("操作系统") % 10000, chapters[0], "|".join(test))
'''


def run_child(code, hashseed):
    env = dict(os.environ, PYTHONHASHSEED=str(hashseed), PYTHONIOENCODING="utf-8")
    path = os.path.join(HERE, "data", "paragraphs-clean.jsonl")
    out = subprocess.run([sys.executable, "-c", code, path], env=env,
                         capture_output=True, text=True, encoding="utf-8").stdout
    h, first, test = out.split(" ", 2)
    return h, first, hashlib.sha256(test.strip().encode()).hexdigest()[:8]


def main():
    out = {}
    print("1) 固定 random.seed(0)，把“集合转成的列表”打乱，"
          "取 8 章做测试集；运行三次")
    rows1 = []
    for s in [1, 2, 3]:
        h, first, th = run_child(CHILD, s)
        rows1.append([s, h, first, th])
        print(f"   PYTHONHASHSEED={s}：hash('操作系统') % 10000 = {h:>4}，"
              f"测试集指纹 {th}")
    fixed = CHILD.replace("list({", "sorted({")
    rows2 = []
    for s in [1, 2, 3]:
        h, first, th = run_child(fixed, s)
        rows2.append([s, first, th])
    print(f"   把 list(集合) 换成 sorted(集合)：三次的测试集指纹 "
          + "、".join(r[2] for r in rows2))
    out["hashseed"] = {"list": rows1, "sorted": rows2}

    print("\n2) 数据增加以后，旧数据会不会换边（测试集占 20%）")
    path = os.path.join(HERE, "data", "paragraphs-clean.jsonl")
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    ids = [r["id"] for r in rows]
    old, new = ids[:2293], ids                  # 第一版 2293 段，后来又加了 300 段

    def perm_split(id_list, seed=0):            # 做法 A：固定种子打乱，取前 20%
        p = np.random.default_rng(seed).permutation(len(id_list))
        return {id_list[i] for i in p[:len(id_list) // 5]}

    def hash_split(id_list, seed=0):            # 做法 B：每段按自己的哈希决定
        return {i for i in id_list if split.bucket(str(i), seed) < 0.2}
    for name, fn in [("固定种子打乱", perm_split), ("按 id 的哈希", hash_split)]:
        t_old, t_new = fn(old), fn(new)
        moved = len(t_old - t_new)
        print(f"   {name}：第一版测试集 {len(t_old)} 段，第二版里有 {moved} 段"
              f"（{moved / len(t_old):.0%}）跑到了训练集")
        out[name] = [len(t_old), moved]

    print("\n3) 浮点数的加法不满足结合律：同样 100 万个 float32，换个顺序相加")
    x = np.random.default_rng(0).standard_normal(1_000_000).astype(np.float32)
    orders = {"原顺序": x, "从小到大": np.sort(x), "倒过来": x[::-1]}
    sums = {k: float(np.cumsum(v, dtype=np.float32)[-1]) for k, v in orders.items()}
    for k, v in sums.items():
        print(f"   逐个相加，{k}：{v:.6f}")
    print(f"   用 float64 再算一遍：{float(x.astype(np.float64).sum()):.6f}")
    out["float"] = sums

    print("\n4) 记下运行环境")
    env = {"python": platform.python_version(), "numpy": np.__version__,
           "系统": platform.system() + " " + platform.release(),
           "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED", "（未设置）")}
    for k, v in env.items():
        print(f"   {k}: {v}")
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False)


if __name__ == "__main__":
    main()
