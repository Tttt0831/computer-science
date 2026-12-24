"""按行存还是按列存：同一份段落数据，存成 JSONL（按行）和 mcol（按列），回答两个问题各要读多少字节。
运行：python columnar_demo.py [结果.json]      临时文件写在系统临时目录里，结束时删掉。
"""
import collections
import json
import os
import random
import sys
import tempfile
import time
import zlib

import mcol

HERE = os.path.dirname(os.path.abspath(__file__))
SCHEMA = [("id", "int"), ("category", "str"), ("course", "str"), ("chapter", "int"),
          ("section", "str"), ("kind", "str"), ("text", "str")]


def ljust(s, n):
    """按显示宽度左对齐：一个汉字占两格。"""
    return s + " " * (n - sum(2 if ord(c) > 0x2E7F else 1 for c in s))


def jsonl_scan(path, cond):
    """按行存：不管只要哪一列，都得把每一行完整读出来、解析完。"""
    with open(path, encoding="utf-8") as f:
        return [r for r in map(json.loads, f) if cond(r)]


def main():
    src = os.path.join(HERE, "data", "paragraphs.jsonl")
    rows = [json.loads(line) for line in open(src, encoding="utf-8")]
    d = tempfile.mkdtemp()
    path = os.path.join(d, "p.mcol")
    mcol.write(path, rows, SCHEMA, group_rows=500)
    jsize, msize = os.path.getsize(src), os.path.getsize(path)
    rd = mcol.Reader(path)
    groups = rd.meta["groups"]
    print(f"1) {len(rows)} 行，每 500 行一个行组，共 {len(groups)} 组")
    print(f"   JSONL {jsize / 1e3:.0f} KB，mcol {msize / 1e3:.0f} KB（其中文件尾 {rd.footer / 1e3:.1f} KB）")
    print("   mcol 里每一列占多少（压缩以后）：")
    per_col = {}
    for name, _ in SCHEMA:
        per_col[name] = sum(g["cols"][name]["size"] for g in groups)
        encs = collections.Counter(g["cols"][name]["enc"] for g in groups)
        if dict(SCHEMA)[name] == "int":
            how = "整数"
        elif encs.get("dict") == len(groups):
            how = "字典编码"
        else:
            how = "普通字符串" if not encs.get("dict") else f"{encs['dict']} 组字典编码，其余普通字符串"
        print(f"     {name:<9}{per_col[name] / 1e3:7.1f} KB   {how}")
    rd.close()

    out = {"jsonl": jsize, "mcol": msize, "cols": per_col, "groups": len(groups), "q": {}}
    print("\n2) 问题一：每门课各有多少段？（只需要 course 这一列）")
    t = time.perf_counter()
    n1 = collections.Counter(r["course"] for r in jsonl_scan(src, lambda r: True))
    tj = time.perf_counter() - t
    rd = mcol.Reader(path)
    t = time.perf_counter()
    n2 = collections.Counter(r["course"] for r in rd.scan(["course"]))
    tm = time.perf_counter() - t
    print(f"   JSONL 读 {jsize / 1e3:.0f} KB，{tj * 1000:.1f} ms；"
          f"mcol 读 {rd.bytes_read / 1e3:.1f} KB，{tm * 1000:.1f} ms；结果一样：{n1 == n2}")
    out["q"]["count"] = {"jsonl": jsize, "mcol": rd.bytes_read}
    rd.close()

    print("\n3) 问题二：操作系统课里所有“要点”框的正文（要 course、kind、text 三列）")
    want = "操作系统"
    orders = [("原来的顺序", rows), ("按 course 排序", sorted(rows, key=lambda r: r["course"])),
              ("打乱顺序", random.Random(0).sample(rows, len(rows)))]
    for label, data in orders:
        p2 = os.path.join(d, "q.mcol")
        mcol.write(p2, data, SCHEMA, group_rows=500)
        rd = mcol.Reader(p2)
        got = [r for r in rd.scan(["kind", "text"], where=("course", want)) if r["kind"] == "key"]
        print(f"   {ljust(label, 15)}跳过 {rd.skipped:>2} / {len(groups)} 个行组，"
              f"读 {rd.bytes_read / 1e3:5.1f} KB / {os.path.getsize(p2) / 1e3:.0f} KB，找到 {len(got)} 段")
        out["q"][label] = {"read": rd.bytes_read, "size": os.path.getsize(p2), "skipped": rd.skipped,
                           "found": len(got)}
        rd.close()
    print(f"   （JSONL 不管怎样都要读完 {jsize / 1e3:.0f} KB）")

    print("\n4) 同样用 zlib 压缩（级别 6）：整个 JSONL 文件压一次，和按列分块压缩比")
    whole = len(zlib.compress(open(src, "rb").read(), 6))
    print(f"   JSONL 整个压缩 {whole / 1e3:.0f} KB，mcol {msize / 1e3:.0f} KB")
    out["jsonl_zlib"] = whole

    for f in os.listdir(d):
        os.remove(os.path.join(d, f))
    os.rmdir(d)
    if len(sys.argv) > 1:
        json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False)


if __name__ == "__main__":
    main()
