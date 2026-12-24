"""按章划分训练集和测试集，写入 data/split/。
每门课里，章的编号经过哈希排序，排在最前面的一章做测试，其余做训练：
每门课都在测试集里出现，同一章的段落不会被拆到两边。
近似重复的组（dup_group）跟着组里第一段所在的章走。
运行：python split.py      参数在 params.json 的 split 部分
"""
import hashlib
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def bucket(key, seed):
    """稳定的哈希：同样的 key 和 seed，在哪台机器、哪次运行都得到同一个数。"""
    h = hashlib.sha256(f"{seed}:{key}".encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big") / 2 ** 64


def assign(rows, seed):
    chapter_of = {}
    for r in rows:
        chapter_of.setdefault(r["dup_group"], (r["course"], r["chapter"]))
    by_course = {}
    for course, ch in sorted(set(chapter_of.values()) |
                             {(r["course"], r["chapter"]) for r in rows}):
        by_course.setdefault(course, []).append(ch)
    test = {(c, min(chs, key=lambda ch: bucket(f"{c}#{ch}", seed)))
            for c, chs in by_course.items()}
    return {r["id"]: "test" if chapter_of[r["dup_group"]] in test else "train"
            for r in rows}


def main():
    with open(os.path.join(HERE, "params.json"), encoding="utf-8") as f:
        seed = json.load(f)["split"]["seed"]
    path = os.path.join(HERE, "data", "paragraphs-clean.jsonl")
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    part = assign(rows, seed)
    os.makedirs(os.path.join(HERE, "data", "split"), exist_ok=True)
    for name in ["train", "test"]:
        keep = [r for r in rows if part[r["id"]] == name]
        with open(os.path.join(HERE, "data", "split", name + ".jsonl"), "w",
                  encoding="utf-8", newline="\n") as f:
            for r in keep:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{name}: {len(keep)} 段")


if __name__ == "__main__":
    main()
