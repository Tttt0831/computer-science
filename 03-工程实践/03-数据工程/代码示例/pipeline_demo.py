"""流水线：清洗 → 数据卡、划分 → 训练评测。改动不同的地方，看哪些阶段会重跑。
在一个临时目录里进行，不改动这里的文件。
运行：python pipeline_demo.py [结果.json]
"""
import json
import os
import shutil
import sys
import tempfile

import pipeline

HERE = os.path.dirname(os.path.abspath(__file__))
STAGES = {        # 故意不按顺序写，由 pipeline.order 排
    "train": {"cmd": "python train_eval.py",
              "deps": ["train_eval.py", "textclf.py",
                       "data/split/train.jsonl", "data/split/test.jsonl"],
              "params": ["train"], "outs": ["metrics.json"]},
    "split": {"cmd": "python split.py",
              "deps": ["split.py", "data/paragraphs-clean.jsonl"],
              "params": ["split"],
              "outs": ["data/split/train.jsonl", "data/split/test.jsonl"]},
    "clean": {"cmd": "python clean.py",
              "deps": ["clean.py", "minhash.py", "data/paragraphs.jsonl"],
              "outs": ["data/paragraphs-clean.jsonl", "data/clean-log.json"]},
    "datacard": {"cmd": "python datacard.py",
                 "deps": ["datacard.py", "data/paragraphs-clean.jsonl",
                          "data/clean-log.json"],
                 "outs": ["data/DATACARD.md"]},
}
FILES = ["clean.py", "minhash.py", "datacard.py", "split.py", "train_eval.py",
         "textclf.py", "params.json", "data/paragraphs.jsonl"]


def main():
    tmp = tempfile.mkdtemp(prefix="pipe-")
    for f in FILES:
        os.makedirs(os.path.dirname(os.path.join(tmp, f)), exist_ok=True)
        shutil.copyfile(os.path.join(HERE, f), os.path.join(tmp, f))

    def edit_params(section, key, value):
        p = os.path.join(tmp, "params.json")
        params = json.load(open(p, encoding="utf-8"))
        params[section][key] = value
        json.dump(params, open(p, "w", encoding="utf-8"))

    def append(path, text):
        with open(os.path.join(tmp, path), "a", encoding="utf-8") as f:
            f.write(text)

    print("执行顺序：" + " → ".join(pipeline.order(STAGES)))
    test_file = os.path.join(tmp, "data", "split", "test.jsonl")
    steps = [("第一次运行", lambda: None),
             ("什么都没改，再运行一次", lambda: None),
             ("params.json：train.alpha 0.1 → 0.03",
              lambda: edit_params("train", "alpha", 0.03)),
             ("clean.py 末尾加一行注释",
              lambda: append("clean.py", "\n# 只是一行注释\n")),
             ("删掉 data/split/test.jsonl", lambda: os.remove(test_file)),
             ("params.json：split.seed 0 → 1",
              lambda: edit_params("split", "seed", 1))]
    out = []
    for k, (what, change) in enumerate(steps, 1):
        change()
        rep = pipeline.run(STAGES, tmp)
        acc = json.load(open(os.path.join(tmp, "metrics.json")))["test_acc"]
        print(f"\n{k}) {what}（测试集准确率 {acc:.1%}）")
        print("   " + "  ".join(f"{n} {s}" + (f" {t:.1f}s" if s == "运行" else "")
                                  for n, s, t in rep))
        out.append({"what": what, "rep": rep, "acc": acc})
    lock = json.load(open(os.path.join(tmp, "pipeline.lock"), encoding="utf-8"))
    shutil.rmtree(tmp)
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w", encoding="utf-8") as f:
            json.dump({"steps": out, "lock": lock, "stages": STAGES}, f,
                      ensure_ascii=False)


if __name__ == "__main__":
    main()
