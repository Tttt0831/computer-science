"""从 03-工程实践 前六门课的网页里抽出段落，存成 data/new-paragraphs.jsonl。
这些课不在分类器的 12 个类别里：v6 用它们模拟“上线以后来了没见过的内容”，
debt_demo.py 用它们演示加新类别、重新训练。
抽取和清洗用 03-数据工程 的 make_dataset.py 和 clean.py，规则和训练数据完全一样。
这是一份快照：网页以后再改，这个文件不跟着变。
运行：python snapshot_new.py"""
import glob
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ENG = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ENG, "03-数据工程", "代码示例"))
import clean            # noqa: E402
import make_dataset     # noqa: E402

COURSES = ["01-命令行与Linux", "02-Git与协作", "03-数据工程", "04-实验管理与评测",
           "05-训练规模化", "06-部署与运维"]


def main():
    rows = []
    for d in COURSES:
        for page in sorted(glob.glob(os.path.join(ENG, d, "chapter-*.html"))):
            ex = make_dataset.Extractor()
            with open(page, encoding="utf-8") as f:
                ex.feed(f.read())
            for section, kind, text in ex.out:
                rows.append({"id": len(rows), "course": d.split("-", 1)[1],
                             "chapter": int(os.path.basename(page)[8:10]),
                             "section": section, "kind": kind, "text": text})
    n0 = len(rows)
    for step in (clean.step_whitespace, clean.step_kinds, clean.step_artifacts,
                 clean.step_short, clean.step_exact_dup):
        rows = step(rows)
    os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
    out = os.path.join(HERE, "data", "new-paragraphs.jsonl")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    per = {}
    for r in rows:
        per[r["course"]] = per.get(r["course"], 0) + 1
    print(f"抽出 {n0} 条，清洗后 {len(rows)} 条，sha256 {digest[:12]}")
    for c, n in per.items():
        print(f"   {clean.ljust(c, 16)}{n:>5} 段")


if __name__ == "__main__":
    main()
