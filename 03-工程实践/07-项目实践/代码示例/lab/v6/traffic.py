"""模拟上线以后的流量：带日志启动服务，分三段发请求，每段 400 个。
  第 1 段  全是测试集里的段落：和训练数据是同一类内容
  第 2 段  三成换成 03-工程实践 的段落：分类器没见过的课
  第 3 段  七成换成 03-工程实践 的段落
运行：python traffic.py artifacts/<编号>    日志写到 logs/requests.jsonl"""
import json
import os
import random
import subprocess
import sys

from clf import config, data
from smoke import call

HERE = os.path.dirname(os.path.abspath(__file__))
NEW = os.path.join(HERE, "..", "..", "data", "new-paragraphs.jsonl")
PHASES = [(400, 0.0), (400, 0.3), (400, 0.7)]       # (请求数, 新内容的比例)


def requests(seed=0):
    """按 PHASES 排好要发的段落。返回 [(文字, 是否新内容)]。"""
    cfg = config.load(os.path.join(HERE, "config.json"))
    rows, _ = data.load(cfg["data"])
    test = data.split(rows, cfg["split"], cfg["seed"], cfg["test_ratio"])[1]
    old = [r["text"] for r in test]
    with open(NEW, encoding="utf-8") as f:
        new = [json.loads(line)["text"] for line in f]
    rng = random.Random(seed)
    rng.shuffle(old)
    rng.shuffle(new)
    out, i, j = [], 0, 0
    for n, share in PHASES:
        k = round(n * share)
        part = [(new[(j + m) % len(new)], True) for m in range(k)]
        part += [(old[(i + m) % len(old)], False) for m in range(n - k)]
        i, j = i + n - k, j + k
        rng.shuffle(part)
        out += part
    return out


def main():
    art = sys.argv[1]
    log = os.path.join(HERE, "logs", "requests.jsonl")
    os.makedirs(os.path.dirname(log), exist_ok=True)
    open(log, "w").close()
    cmd = [sys.executable, os.path.join(HERE, "serve.py"), art,
           "--port", "0", "--log", log]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True)
    try:
        base = "http://127.0.0.1:" + proc.stdout.readline().split(":")[-1].strip()
        reqs = requests()
        for text, _ in reqs:
            call(base + "/predict", {"text": text})
    finally:
        proc.terminate()
        proc.wait()
    n_new = sum(n for _, n in reqs)
    print(f"发了 {len(reqs)} 个请求，新内容 {n_new} 个；日志 logs/requests.jsonl")


if __name__ == "__main__":
    main()
