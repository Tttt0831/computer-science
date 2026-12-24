"""实验记录：每次运行写一个目录 runs/<编号>/。
编号是“配置 + 数据哈希 + 代码哈希 + 评估方式”的哈希：四样都一样，就是同一个实验。
目录里有 record.json（这四样、指标、耗时、环境）
和 predictions.jsonl（每一段的预测）。"""
import glob
import hashlib
import json
import os
import platform
import shutil

import numpy as np


def code_digest(root):
    """train.py 和 clf/ 下所有 .py 的哈希：改了一个字，代码哈希就变。"""
    files = sorted(glob.glob(os.path.join(root, "clf", "*.py")))
    files.append(os.path.join(root, "train.py"))
    h = hashlib.sha256()
    for p in files:
        h.update(os.path.relpath(p, root).replace("\\", "/").encode("utf-8"))
        with open(p, "rb") as f:
            h.update(f.read())
    return h.hexdigest()


def run_id(spec):
    text = json.dumps(spec, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:10]


def load(root, rid):
    path = os.path.join(root, "runs", rid, "record.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save(root, rid, spec, metrics, preds, seconds):
    """先写进 <编号>.tmp，写完再改名：中途出错不会留下半条记录。"""
    final = os.path.join(root, "runs", rid)
    tmp = final + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    rec = {"id": rid, **spec, "metrics": metrics, "seconds": round(seconds, 2),
           "env": {"python": platform.python_version(), "numpy": np.__version__}}
    with open(os.path.join(tmp, "record.json"), "w", encoding="utf-8") as f:
        json.dump(rec, f, ensure_ascii=False, indent=1)
    pred_path = os.path.join(tmp, "predictions.jsonl")
    with open(pred_path, "w", encoding="utf-8", newline="\n") as f:
        for i, y, p in preds:
            line = json.dumps({"id": i, "course": y, "pred": p}, ensure_ascii=False)
            f.write(line + "\n")
    os.replace(tmp, final)
    return rec


def all_runs(root):
    out = []
    for path in sorted(glob.glob(os.path.join(root, "runs", "*", "record.json"))):
        with open(path, encoding="utf-8") as f:
            out.append(json.load(f))
    return out
