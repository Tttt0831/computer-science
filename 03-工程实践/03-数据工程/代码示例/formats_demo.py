"""CSV、JSON、JSONL 三种文本格式：同一份段落数据存三遍，看各自的坑。
运行：python formats_demo.py [结果.json]      临时文件写在系统临时目录里，结束时删掉。
"""
import csv
import io
import json
import os
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
FIELDS = ["id", "category", "course", "chapter", "section", "kind", "text"]


def load():
    with open(os.path.join(HERE, "data", "paragraphs.jsonl"), encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def write_all(rows, d):
    with open(os.path.join(d, "p.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(d, "p.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False)
    with open(os.path.join(d, "p.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_csv(text):
    return list(csv.DictReader(io.StringIO(text, newline="")))


def read_json(text):
    return json.loads(text)


def read_jsonl(text):
    out = []
    for line in text.split("\n"):
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass                     # 坏掉的一行跳过，别的行不受影响
    return out


def main():
    rows = load()
    d = tempfile.mkdtemp()
    write_all(rows, d)
    files = {k: open(os.path.join(d, "p." + k), encoding="utf-8", newline="").read()
             for k in ("csv", "json", "jsonl")}

    print(f"1) {len(rows)} 段文字，三种格式的大小")
    for k, text in files.items():
        print(f"   p.{k:<6}{len(text.encode()) / 1e6:.2f} MB")
    print(f"   正文本身 {sum(len(r['text'].encode()) for r in rows) / 1e6:.2f} MB；"
          f"JSON 和 JSONL 每一行都重复写一遍 7 个字段名")

    def show(r, whole=True):
        small = {k: r[k] for k in ("id", "chapter", "text")}
        buf = io.StringIO()
        csv.writer(buf).writerow(small.values())
        for line in buf.getvalue().rstrip("\r\n").split("\n"):
            print("   CSV   │" + line)                # │ 只是为了看清每一行从哪里开始
        if whole:
            print("   JSONL │" + json.dumps(small, ensure_ascii=False))
        else:                                        # 只看 text 字段，免得这一行太长
            print("   JSON  │" + json.dumps(r["text"], ensure_ascii=False))

    shortest = lambda cond: min((r for r in rows if cond(r["text"])), key=lambda r: len(r["text"]))
    r = shortest(lambda t: '"' in t and "," in t)
    print(f"\n2) 第 {r['id']} 段：正文里有逗号和双引号")
    show(r)
    r = shortest(lambda t: "\n" in t)
    print(f"   第 {r['id']} 段：从网页抽出来时带着换行和缩进")
    show(r, whole=False)

    lines = files["csv"].split("\n")
    bad = sum(1 for ln in lines[1:] if ln and len(ln.split(",")) != len(FIELDS))
    print(f"\n3) 用 line.split(',') 自己切 CSV")
    print(f"   文件有 {len(lines) - 1} 行（数据只有 {len(rows)} 条），"
          f"切出来字段数不等于 7 的有 {bad} 行")

    back = read_csv(files["csv"])[0]
    print("\n4) 类型：CSV 里一切都是字符串")
    print(f"   原来：chapter = {rows[0]['chapter']!r}，读回来：chapter = {back['chapter']!r}")
    print(f"   邮编、学号这类以 0 开头的编号，交给 int() 或者表格软件，'007' 就变成了 {int('007')}")
    print(f"   JSON 区分数字和字符串：{json.dumps({'chapter': 1, 'code': '007'})}")
    nan = json.dumps({"loss": float("nan")})
    print(f"   但 Python 会写出不合规的 JSON：{nan}（标准里没有 NaN，别的语言会拒绝读）")
    try:
        json.dumps({"loss": float("nan")}, allow_nan=False)
    except ValueError as e:
        print(f"   加 allow_nan=False 就会当场报错：\n     ValueError: {e}")

    print("\n5) 文件写到一半断电：只留下前 60% 的字节")
    res = {}
    for k, reader in (("json", read_json), ("jsonl", read_jsonl), ("csv", read_csv)):
        cut = files[k][: int(len(files[k]) * 0.6)]
        try:
            got = reader(cut)
            msg = f"读出 {len(got)} 条"
            if k == "csv":
                last = got[-1]
                full = rows[int(last["id"])]
                msg += f"；最后一条的正文 {len(last['text'] or '')} 字，原来有 {len(full['text'])} 字，没有任何报错"
        except json.JSONDecodeError as e:
            got, msg = [], f"一条也读不出来：{type(e).__name__}"
        res[k] = len(got)
        print(f"   p.{k:<6}{msg}")

    print("\n6) 读入整份文件的时间（取三次里最快的）")
    for k, reader in (("csv", read_csv), ("json", read_json), ("jsonl", read_jsonl)):
        best = min(_time(reader, files[k]) for _ in range(3))
        print(f"   p.{k:<6}{best * 1000:5.1f} ms")

    for f in os.listdir(d):
        os.remove(os.path.join(d, f))
    os.rmdir(d)
    if len(sys.argv) > 1:
        json.dump({"sizes": {k: len(v.encode()) for k, v in files.items()}, "cut": res, "total": len(rows)},
                  open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False)


def _time(fn, arg):
    t = time.perf_counter()
    fn(arg)
    return time.perf_counter() - t


if __name__ == "__main__":
    main()
