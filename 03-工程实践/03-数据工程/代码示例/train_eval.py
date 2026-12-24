"""训练和评测：在 data/split/train.jsonl 上训练，在 test.jsonl 上测，
结果写入 metrics.json。
运行：python train_eval.py      参数在 params.json 的 train 部分
"""
import json
import os

import numpy as np

import textclf

HERE = os.path.dirname(os.path.abspath(__file__))


def read(name):
    path = os.path.join(HERE, "data", "split", name + ".jsonl")
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def main():
    with open(os.path.join(HERE, "params.json"), encoding="utf-8") as f:
        p = json.load(f)["train"]
    train, test = read("train"), read("test")
    rows = train + test
    courses = sorted({r["course"] for r in rows})
    y = np.array([courses.index(r["course"]) for r in rows])
    X = textclf.featurize([r["text"] for r in rows], tuple(p["ngram"]))
    tr, te = np.arange(len(train)), np.arange(len(train), len(rows))
    acc = textclf.accuracy(X, y, tr, te, len(courses), alpha=p["alpha"])
    with open(os.path.join(HERE, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"test_acc": round(acc, 4), "train": len(train),
                   "test": len(test)}, f)
    print(f"测试集准确率 {acc:.1%}（训练 {len(train)} 段，测试 {len(test)} 段）")


if __name__ == "__main__":
    main()
