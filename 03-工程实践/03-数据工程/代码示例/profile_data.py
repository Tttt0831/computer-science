"""先看数据：拿到一份数据，先不清洗，只统计它长什么样。
运行：python profile_data.py [结果.json]
"""
import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def ljust(s, n):
    """按显示宽度左对齐：一个汉字占两格。"""
    return s + " " * (n - sum(2 if ord(c) > 0x2E7F else 1 for c in s))


def main():
    path = os.path.join(HERE, "data", "paragraphs.jsonl")
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    n = len(rows)
    print(f"1) 一共 {n} 条，字段：{', '.join(rows[0])}")
    kinds = collections.Counter(r["kind"] for r in rows)
    top = kinds.most_common(8)
    print("   按类型：" + "，".join(f"{k} {v}" for k, v in top[:4]))
    print("           " + "，".join(f"{k} {v}" for k, v in top[4:]) + f"，其余 {len(kinds) - 8} 种")

    lens = sorted(len(r["text"].strip()) for r in rows)
    q = lambda p: lens[min(n - 1, int(p * n))]
    print(f"\n2) 正文长度（去掉首尾空白后的字数）")
    print(f"   最短 {lens[0]}，四分位 {q(.25)} / {q(.5)} / {q(.75)}，最长 {lens[-1]}")
    for lo, hi in [(0, 2), (3, 9), (10, 49), (50, 149), (150, 10**9)]:
        k = sum(lo <= x <= hi for x in lens)
        label = f"{lo}–{hi} 字" if hi < 10**9 else f"{lo} 字以上"
        print(f"   {ljust(label, 12)}{k:>5} 条  {'█' * round(40 * k / n)}")

    print("\n3) 出现次数最多的正文")
    c = collections.Counter(r["text"].strip() for r in rows)
    for t, k in c.most_common(6):
        print(f"   {k:>4} 次  {t!r}")
    dup = sum(k - 1 for k in c.values() if k > 1)
    print(f"   完全相同的正文一共多出 {dup} 条（{dup / n:.0%}）")

    print("\n4) 看不见的问题")
    checks = [("首尾有空白", lambda t: t != t.strip()),
              ("中间有换行", lambda t: "\n" in t.strip()),
              ("连续两个以上空格", lambda t: "  " in t.strip()),
              ("以“核心问题”开头", lambda t: t.startswith("核心问题")),
              ("以“基础”“进阶”“挑战”结尾",
               lambda t: t.rstrip().endswith(("基础", "进阶", "挑战")))]
    found = {}
    for name, test in checks:
        hit = [r for r in rows if test(r["text"])]
        found[name] = len(hit)
        if not hit:
            print(f"   {name}：0 条")
            continue
        t = hit[0]["text"]
        eg = repr(t[:16]) if not name.endswith("结尾") else "'…" + t.rstrip()[-12:] + "'"
        print(f"   {name}：{len(hit)} 条，例如 {eg}")
    empty = collections.Counter(r["kind"] for r in rows if not r["section"])
    print(f"   section 为空：{sum(empty.values())} 条，"
          + "，".join(f"{k} {v}" for k, v in empty.items()))

    if len(sys.argv) > 1:
        out = {"n": n, "kinds": kinds.most_common(), "lens": [len(r["text"].strip()) for r in rows],
               "kind_of": [r["kind"] for r in rows], "found": found}
        json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False)


if __name__ == "__main__":
    main()
