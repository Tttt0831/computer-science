"""模式校验：先写下“每一列应该是什么”，再让程序逐条检查。从零写一个很小的校验器。
运行：python schema_check.py [结果.json]
"""
import csv
import io
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
KINDS = {"p", "li", "td", "th", "key", "tip", "warn", "note", "def", "deep", "summary",
         "lead", "question", "eyebrow", "viz-title", "viz-hint", "map-title", "small",
         "math", "math-block", "muted", "figcaption"}


# 每条规则是一个函数：拿到值（和整列的值），返回 True 表示合格
def is_int(v, col=None):
    return isinstance(v, int) and not isinstance(v, bool)


def is_str(v, col=None):
    return isinstance(v, str)


def one_of(choices):
    return lambda v, col=None: v in choices


def between(lo, hi):
    return lambda v, col=None: isinstance(v, (int, float)) and lo <= v <= hi


def nonempty(v, col=None):
    return isinstance(v, str) and v.strip() != ""


def trimmed(v, col=None):
    return isinstance(v, str) and v == v.strip()


def min_len(n):
    return lambda v, col=None: isinstance(v, str) and len(v.strip()) >= n


def unique(v, col):
    return col[v] == 1


SCHEMA = {
    "id":       [("整数", is_int), ("不重复", unique)],
    "category": [("取值合法", one_of({"计算机科学基础", "PyTorch"}))],
    "course":   [("非空字符串", nonempty)],
    "chapter":  [("整数", is_int), ("在 1 到 10 之间", between(1, 10))],
    "section":  [("非空", nonempty)],
    "kind":     [("取值合法", one_of(KINDS))],
    "text":     [("字符串", is_str), ("首尾没有空白", trimmed),
                 ("至少 2 个字", min_len(2))],
}


def ljust(s, n):
    """按显示宽度左对齐：一个汉字占两格。"""
    return s + " " * (n - sum(2 if ord(c) > 0x2E7F else 1 for c in s))


def validate(rows, schema):
    """返回 {(列, 规则名): [不合格的行号...]}。"""
    bad = {}
    for name, rules in schema.items():
        values = [r.get(name) for r in rows]
        counts = {}
        for v in values:
            counts[v] = counts.get(v, 0) + 1
        for rule_name, rule in rules:
            bad[(name, rule_name)] = [i for i, v in enumerate(values)
                                      if not rule(v, counts)]
    missing = [i for i, r in enumerate(rows) if set(r) != set(schema)]
    bad[("（整行）", "字段齐全、没有多余字段")] = missing
    return bad


def report(rows, bad, title):
    print(title)
    total = set()
    for (col, rule), idx in bad.items():
        total.update(idx)
        mark = "✓" if not idx else "✗"
        eg = f"  例如第 {idx[0]} 条：{str(rows[idx[0]].get(col))[:12]!r}" if idx else ""
        print(f"   {mark} {ljust(col, 10)}{ljust(rule, 22)}{len(idx):>5}{eg}")
    print(f"   至少违反一条规则的：{len(total)} / {len(rows)} 条")
    return total


def main():
    path = os.path.join(HERE, "data", "paragraphs.jsonl")
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    bad = report(rows, validate(rows, SCHEMA), "1) 原始数据")

    # 有人把数据导出成 CSV 给标注员，再导回来
    buf = io.StringIO()
    w = csv.DictWriter(buf, list(SCHEMA))
    w.writeheader()
    w.writerows(rows)
    back = list(csv.DictReader(io.StringIO(buf.getvalue())))
    bad2 = report(back, validate(back, SCHEMA), "\n2) 经过一次 CSV 导出再导入")

    if len(sys.argv) > 1:
        out = {"rules": [[c, r, len(i), i[:5], [str(rows[j].get(c))[:40] for j in i[:5]]]
                         for (c, r), i in validate(rows, SCHEMA).items()],
               "csv_rules": [[c, r, len(i), i[:5], [str(back[j].get(c))[:40] for j in i[:5]]]
                             for (c, r), i in validate(back, SCHEMA).items()],
               "bad": len(bad), "n": len(rows), "csv_bad": len(bad2)}
        json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False)


if __name__ == "__main__":
    main()
