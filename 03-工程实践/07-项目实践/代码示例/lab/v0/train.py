# 课程段落分类器 v0：一个脚本。读入段落，随机分两成做测试，
# 用字的 1、2-gram 训练朴素贝叶斯，打印测试集上的准确率。
import json
import math
import random
from collections import Counter, defaultdict

PATH = "../../../../03-数据工程/代码示例/data/paragraphs-clean.jsonl"
rows = [json.loads(line) for line in open(PATH, encoding="utf-8")]
random.shuffle(rows)
cut = int(len(rows) * 0.8)
train, test = rows[:cut], rows[cut:]


def grams(text):
    t = " ".join(text.split())
    return [t[i:i + n] for n in (1, 2) for i in range(len(t) - n + 1)]


count = defaultdict(Counter)        # 每门课里，每个 n-gram 出现了几次
docs = Counter()                    # 每门课有几段
for r in train:
    docs[r["course"]] += 1
    count[r["course"]].update(grams(r["text"]))
vocab = {g for c in count.values() for g in c}
total = {c: sum(cnt.values()) for c, cnt in count.items()}


def predict(text):
    def score(c):
        s = math.log(docs[c] / len(train))
        for g in grams(text):
            s += math.log((count[c][g] + 0.1) / (total[c] + 0.1 * len(vocab)))
        return s
    return max(count, key=score)


right = sum(predict(r["text"]) == r["course"] for r in test)
print(f"测试集 {len(test)} 段，准确率 {right / len(test):.1%}")
