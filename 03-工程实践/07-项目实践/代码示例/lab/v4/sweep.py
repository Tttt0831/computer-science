"""一批参数一起跑：alpha 5 个值 × ngram 4 种，共 20 组，全部用交叉验证，记进 runs/。
运行：python sweep.py       跑过的直接读记录，所以中途停了再运行会接着跑"""
import itertools
import os
import time

import train
from clf import config

GRID = {"alpha": [0.01, 0.03, 0.1, 0.3, 1.0],
        "ngram": [[1], [1, 2], [1, 2, 3], [2, 3]]}


def main():
    base = config.load(os.path.join(train.HERE, "config.json"))
    t0, new = time.perf_counter(), 0
    for alpha, ngram in itertools.product(GRID["alpha"], GRID["ngram"]):
        rec, cached = train.run(dict(base, alpha=alpha, ngram=ngram))
        new += not cached
    n = len(GRID["alpha"]) * len(GRID["ngram"])
    secs = time.perf_counter() - t0
    print(f"{n} 组参数：新跑 {new} 组，读旧记录 {n - new} 组，用时 {secs:.1f} 秒")


if __name__ == "__main__":
    main()
