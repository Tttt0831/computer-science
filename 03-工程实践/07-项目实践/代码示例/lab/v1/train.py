"""课程段落分类器 v1：参数都放进 config.json，随机数用固定的种子。
运行：python train.py                       用 config.json 里的参数
      python train.py --set seed=3 alpha=0.5  临时改几项（类型和键名都会检查）
config.json 里的相对路径按 config.json 所在的目录算，在哪个目录下运行都一样。"""
import json
import math
import os
import random
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))


def load_config(argv):
    with open(os.path.join(HERE, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    sets = argv[argv.index("--set") + 1:] if "--set" in argv else []
    for item in sets:
        key, _, text = item.partition("=")
        if key not in cfg:
            sys.exit(f"没有这个参数：{key}（可以用的有 {', '.join(cfg)}）")
        value = json.loads(text) if text[:1] in "[0123456789-" else text
        if type(value) is not type(cfg[key]) and not (
                isinstance(value, int) and isinstance(cfg[key], float)):
            sys.exit(f"{key} 应该是 {type(cfg[key]).__name__}，给的是 {text}")
        cfg[key] = value
    cfg["data"] = os.path.normpath(os.path.join(HERE, cfg["data"]))
    return cfg


def grams(text, ns):
    t = " ".join(text.split())
    return [t[i:i + n] for n in ns for i in range(len(t) - n + 1)]


def train_nb(rows, ns, alpha):
    count, docs = defaultdict(Counter), Counter()
    for r in rows:
        docs[r["course"]] += 1
        count[r["course"]].update(grams(r["text"], ns))
    vocab = {g for c in count.values() for g in c}
    total = {c: sum(cnt.values()) for c, cnt in count.items()}

    def predict(text):
        gs = grams(text, ns)

        def score(c):
            s = math.log(docs[c] / len(rows))
            for g in gs:
                p = (count[c][g] + alpha) / (total[c] + alpha * len(vocab))
                s += math.log(p)
            return s
        return max(sorted(count), key=score)
    return predict


def main():
    cfg = load_config(sys.argv)
    print("配置", json.dumps({k: v for k, v in cfg.items() if k != "data"}))
    rows = [json.loads(line) for line in open(cfg["data"], encoding="utf-8")]
    random.Random(cfg["seed"]).shuffle(rows)
    cut = int(len(rows) * (1 - cfg["test_ratio"]))
    train, test = rows[:cut], rows[cut:]
    predict = train_nb(train, cfg["ngram"], cfg["alpha"])
    right = sum(predict(r["text"]) == r["course"] for r in test)
    print(f"训练集 {len(train)} 段，测试集 {len(test)} 段，"
          f"准确率 {right / len(test):.1%}")


if __name__ == "__main__":
    main()
