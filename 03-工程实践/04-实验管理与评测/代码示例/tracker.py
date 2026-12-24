"""从零写的实验追踪：每次运行一个目录，记下配置、环境、过程和结果。
  runs/<编号>/config.json    这次运行的完整配置（合并之后的）
  runs/<编号>/meta.json      代码和数据的哈希、库版本、命令、开始时间
  runs/<编号>/metrics.jsonl  过程中记下的指标，一行一条
  runs/<编号>/summary.json   最终结果和用时
  runs/<编号>/preds.json     每个样本的预测，留给误差分析
编号由“配置 + 代码哈希 + 数据哈希”算出：输入完全相同，编号就相同。
"""
import hashlib
import json
import os
import platform
import sys
import time

import numpy as np


def file_hash(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:12]


def flatten(d, prefix=""):
    """{"model": {"alpha": 0.1}} → {"model.alpha": 0.1}"""
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flatten(v, prefix + k + "."))
        else:
            out[prefix + k] = v
    return out


class Run:
    def __init__(self, root, config, code=(), data=()):
        self.config = config
        self.meta = {
            "code": {os.path.basename(p): file_hash(p) for p in code},
            "data": {os.path.basename(p): file_hash(p) for p in data},
            "python": platform.python_version(), "numpy": np.__version__,
            # 命令里的路径只留文件名：完整路径里常有用户名，也换台机器就不对了
            "command": " ".join(os.path.basename(a) if "/" in a or "\\" in a
                                else a for a in sys.argv),
            "start": time.strftime("%Y-%m-%d %H:%M:%S")}
        key = json.dumps([config, self.meta["code"], self.meta["data"]],
                         sort_keys=True)
        self.id = hashlib.sha256(key.encode("utf-8")).hexdigest()[:8]
        self.dir = os.path.join(root, self.id)

    def done(self):
        """同样的输入以前跑完过吗？"""
        return os.path.exists(os.path.join(self.dir, "summary.json"))

    def start(self):
        os.makedirs(self.dir, exist_ok=True)
        self._write("config.json", self.config)
        self._write("meta.json", self.meta)
        open(os.path.join(self.dir, "metrics.jsonl"), "w").close()
        self.t0 = time.time()
        return self

    def log(self, step, **metrics):
        with open(os.path.join(self.dir, "metrics.jsonl"), "a",
                  encoding="utf-8", newline="\n") as f:
            f.write(json.dumps({"step": step, **metrics}) + "\n")

    def finish(self, preds=None, **summary):
        if preds is not None:
            self._write("preds.json", preds)
        summary["seconds"] = round(time.time() - self.t0, 2)
        self._write("summary.json", summary)

    def _write(self, name, obj):
        with open(os.path.join(self.dir, name), "w", encoding="utf-8",
                  newline="\n") as f:
            json.dump(obj, f, ensure_ascii=False, indent=1, sort_keys=True)


def load_runs(root):
    """读出全部跑完的运行，每个是 {"id", "config", "meta", "summary"}。"""
    runs = []
    for rid in sorted(os.listdir(root)):
        d = os.path.join(root, rid)
        if not os.path.exists(os.path.join(d, "summary.json")):
            continue
        r = {"id": rid}
        for name in ["config", "meta", "summary"]:
            with open(os.path.join(d, name + ".json"), encoding="utf-8") as f:
                r[name] = json.load(f)
        runs.append(r)
    return runs


def diff(a, b):
    """两次运行哪里不同：配置、代码、数据、结果。"""
    out = []
    for part in ["config", "meta.code", "meta.data", "summary"]:
        x, y = a, b
        for key in part.split("."):
            x, y = x[key], y[key]
        fx, fy = flatten(x), flatten(y)
        for k in sorted(set(fx) | set(fy)):
            if k == "seconds" or fx.get(k) == fy.get(k):
                continue
            out.append((part, k, fx.get(k), fy.get(k)))
    return out
