"""数据卡：把数据集“是什么、怎么来的、有什么问题、能拿来做什么”写下来。
统计部分由程序从数据里算出来，说明部分是人写的。结果写入 data/DATACARD.md。
运行：python datacard.py      （先运行 clean.py）
"""
import collections
import hashlib
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))

NOTES = """## 来源与生成方式

- 来源：本站“计算机科学基础”和“PyTorch”两个大类的 53 个章节页（HTML）。
- 抽取：make_dataset.py 用 html.parser 抽出段落、列表项、提示框等，原样保留。
- 清洗：clean.py，步骤和每一步的数量见下文。

## 已知问题和局限

- 全部文字出自同一位作者，用词和句式比真实世界的文本单一。
- 各门课的条数不均衡，最多的是最少的 {ratio:.1f} 倍。
- 同一章、同一节的段落主题高度相关：随机划分时，测试集里的段落
  往往能在训练集里找到“邻居”，准确率会偏高。划分时请按章分组。
- 交互图的说明文字（viz-hint）常常提到图里的具体元素，离开网页不好理解。

## 适合的用途

- 练习文本分类（由段落预测所属课程）、检索、去重等数据处理方法。

## 不适合的用途

- 评价通用中文模型的能力；作为任何事实的权威来源。
"""


def main():
    path = os.path.join(HERE, "data", "paragraphs-clean.jsonl")
    raw = open(path, "rb").read()
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines()]
    log = json.load(open(os.path.join(HERE, "data", "clean-log.json"), encoding="utf-8"))
    lens = sorted(len(r["text"]) for r in rows)
    q = lambda p: lens[int(p * (len(lens) - 1))]
    by_course = collections.Counter((r["category"], r["course"]) for r in rows)
    kinds = collections.Counter(r["kind"] for r in rows)
    groups = collections.Counter(r["dup_group"] for r in rows)
    lines = ["# 数据卡：课程段落数据集", "",
             f"- 文件：data/paragraphs-clean.jsonl，{len(rows)} 条，{len(raw) / 1e6:.2f} MB",
             f"- 版本：内容的 SHA-256 前 12 位 {hashlib.sha256(raw).hexdigest()[:12]}",
             "- 字段：id、category、course、chapter、section、kind、text、dup_group", "",
             NOTES.strip().format(ratio=max(by_course.values()) / min(by_course.values())),
             "", "## 规模与分布", "",
             "| 大类 | 课程 | 条数 |", "| --- | --- | ---: |"]
    for (cat, course), k in sorted(by_course.items()):
        lines.append(f"| {cat} | {course} | {k} |")
    lines += ["", f"- 正文长度（字）：最短 {lens[0]}，中位数 {q(.5)}，"
                  f"90% 分位 {q(.9)}，最长 {lens[-1]}",
              "- 段落类型：" + "，".join(f"{k} {v}" for k, v in kinds.most_common()[:5]),
              "  " + "，".join(f"{k} {v}" for k, v in kinds.most_common()[5:]),
              f"- 近似重复组（Jaccard ≥ 0.5）：{sum(1 for v in groups.values() if v > 1)} 组",
              "", "## 清洗步骤", "", "| 步骤 | 之后剩下 | 改动的条数 |", "| --- | ---: | ---: |"]
    for name, n, changed in log:
        lines.append(f"| {name} | {n} | {changed or ''} |")
    text = "\n".join(lines) + "\n"
    with open(os.path.join(HERE, "data", "DATACARD.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
