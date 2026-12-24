"""从零写一个很小的数据流水线（思路同 make、DVC）。
每个阶段声明：命令、依赖的文件、用到的参数、产出的文件。
阶段的指纹 = 命令 + 每个依赖文件的内容哈希 + 用到的参数。
指纹和上次一样、产出也都在，就跳过；否则重跑。下游只看自己的依赖，
所以上游重跑了、但产出一个字节都没变时，下游照样跳过。
"""
import hashlib
import json
import os
import subprocess
import sys
import time

from data_version import file_hash


def order(stages):
    """拓扑排序：A 的依赖里有 B 的产出，B 就要排在 A 前面。"""
    made_by = {o: name for name, st in stages.items() for o in st["outs"]}
    need = {name: {made_by[d] for d in st["deps"] if d in made_by}
            for name, st in stages.items()}
    done = []
    while need:
        ready = sorted(n for n, pre in need.items() if pre <= set(done))
        if not ready:
            raise ValueError("依赖里有环")
        done.extend(ready)
        for n in ready:
            del need[n]
    return done


def fingerprint(st, root, params):
    h = hashlib.sha256(st["cmd"].encode())
    for d in sorted(st["deps"]):
        h.update(f"{d}:{file_hash(os.path.join(root, d))}".encode())
    for k in sorted(st.get("params", [])):
        h.update(f"{k}={json.dumps(params[k], sort_keys=True)}".encode())
    return h.hexdigest()[:12]


def run(stages, root):
    lock_path = os.path.join(root, "pipeline.lock")
    lock = {}
    if os.path.exists(lock_path):
        lock = json.load(open(lock_path, encoding="utf-8"))
    with open(os.path.join(root, "params.json"), encoding="utf-8") as f:
        params = json.load(f)
    report = []
    for name in order(stages):
        st, old = stages[name], lock.get(name, {})
        fp = fingerprint(st, root, params)
        outs_ok = all(os.path.exists(os.path.join(root, o)) and
                      old.get("outs", {}).get(o) == file_hash(os.path.join(root, o))
                      for o in st["outs"])
        if old.get("fp") == fp and outs_ok:
            report.append((name, "跳过", 0.0))
            continue
        t = time.time()
        cmd = [sys.executable] + st["cmd"].split()[1:]
        subprocess.run(cmd, cwd=root, check=True, stdout=subprocess.DEVNULL)
        lock[name] = {"fp": fp, "outs": {o: file_hash(os.path.join(root, o))
                                         for o in st["outs"]}}
        report.append((name, "运行", time.time() - t))
    with open(lock_path, "w", encoding="utf-8") as f:
        json.dump(lock, f, indent=1)
    return report
