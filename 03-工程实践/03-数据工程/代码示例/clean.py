"""清洗流水线：把 data/paragraphs.jsonl 变成 data/paragraphs-clean.jsonl。
每一步只做一件事，并记下这一步改了或去掉了多少条，最后写进 data/clean-log.json。
运行：python clean.py
"""
import json
import os
import re
import sys

import minhash

HERE = os.path.dirname(os.path.abspath(__file__))
KEEP_KINDS = {"p", "li", "key", "tip", "warn", "note", "def", "deep",
              "lead", "question", "viz-hint"}
LEVEL = re.compile(r"(基础|进阶|挑战)$")


def ljust(s, n):
    """按显示宽度左对齐：一个汉字占两格。"""
    return s + " " * (n - sum(2 if ord(c) > 0x2E7F else 1 for c in s))


def step_whitespace(rows):
    """规范空白：去掉首尾空白，中间连续的空白换成一个空格。"""
    for r in rows:
        r["text"] = re.sub(r"\s+", " ", r["text"]).strip()
    return rows


def step_kinds(rows):
    """只留下成段的文字：去掉表格单元格、“查看解答”按钮、章节标签等网页零件。"""
    return [r for r in rows if r["kind"] in KEEP_KINDS]


def step_artifacts(rows):
    """修复抽取时粘上去的字：“核心问题”前缀、练习题末尾的难度标签。"""
    for r in rows:
        if r["kind"] == "question" and r["text"].startswith("核心问题"):
            r["text"] = r["text"][4:].strip()
        r["text"] = LEVEL.sub("", r["text"]).strip()
    return rows


def step_short(rows, n=8):
    """去掉太短的：不到 8 个字的，多半是碎片。"""
    return [r for r in rows if len(r["text"]) >= n]


def step_exact_dup(rows):
    """完全相同的只留第一条。"""
    seen, out = set(), []
    for r in rows:
        if r["text"] not in seen:
            seen.add(r["text"])
            out.append(r)
    return out


def step_near_dup(rows, threshold=0.5):
    """近似重复不删，标上同一个组号，划分数据时让它们待在同一边。"""
    sets = [minhash.shingles(r["text"]) for r in rows]
    mh = minhash.MinHasher(128)
    sigs = [mh.signature(s) for s in sets]
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, j in minhash.lsh_candidates(sigs, 32, 4):
        if minhash.jaccard(sets[i], sets[j]) >= threshold:
            parent[find(i)] = find(j)
    for i, r in enumerate(rows):
        r["dup_group"] = find(i)
    return rows


def diff_examples(before, after, n=6):
    """这一步改了的（前后对照）和去掉的（按类型计数，再举几个例子）。"""
    kept = {r["id"]: r for r in after}
    changed = [[a["text"], kept[a["id"]]["text"]] for a in before
               if a["id"] in kept and a["text"] != kept[a["id"]]["text"]]
    gone = [a for a in before if a["id"] not in kept]
    kinds = {}
    for a in gone:
        kinds[a["kind"]] = kinds.get(a["kind"], 0) + 1
    step = max(1, len(changed) // n)
    return {"changed": changed[::step][:n], "gone_kinds": kinds,
            "gone": [[a["kind"], a["text"]] for a in gone[::max(1, len(gone) // n)][:n]]}


STEPS = [("规范空白", step_whitespace), ("只留成段的文字", step_kinds),
         ("修复抽取问题", step_artifacts), ("去掉不到 8 个字的", step_short),
         ("去掉完全重复", step_exact_dup), ("标记近似重复", step_near_dup)]


def main():
    path = os.path.join(HERE, "data", "paragraphs.jsonl")
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    log = [["原始数据", len(rows), 0]]
    examples = [[]]
    print("1) 每一步之后剩下的条数")
    print(f"   {ljust('原始数据', 20)}{len(rows):>6} 条")
    for name, fn in STEPS:
        before = [dict(r) for r in rows]
        rows = fn(rows)
        changed = sum(1 for a, b in zip(before, rows) if a["text"] != b["text"]) if len(before) == len(rows) else 0
        log.append([name, len(rows), changed])
        examples.append(diff_examples(before, rows))
        gone = len(before) - len(rows)
        extra = f"  改了 {changed} 条" if changed else (f"  去掉 {gone} 条" if gone else "")
        print(f"   {ljust(name, 20)}{len(rows):>6} 条{extra}")
    groups = {}
    for r in rows:
        groups.setdefault(r["dup_group"], []).append(r["id"])
    multi = [g for g in groups.values() if len(g) > 1]
    print(f"   近似重复的组：{len(multi)} 组，涉及 {sum(len(g) for g in multi)} 条")
    out = os.path.join(HERE, "data", "paragraphs-clean.jsonl")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(HERE, "data", "clean-log.json"), "w", encoding="utf-8") as f:
        json.dump(log, f, ensure_ascii=False)
    print(f"   写入 data/paragraphs-clean.jsonl，{os.path.getsize(out) / 1e6:.2f} MB")
    if len(sys.argv) > 1:            # 给网页用的例子：每一步改了什么、去掉了什么
        dup = [[next(r for r in rows if r["id"] == i)["text"] for i in g] for g in multi]
        with open(sys.argv[1], "w", encoding="utf-8") as f:
            json.dump({"log": log, "examples": examples, "dup": dup}, f, ensure_ascii=False)


if __name__ == "__main__":
    main()
