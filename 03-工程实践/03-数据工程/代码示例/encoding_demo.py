"""字符编码：同一段文字的字节、乱码从哪里来、看起来一样的字符串为什么不相等。
运行：python -X utf8 encoding_demo.py      （-X utf8 让输出用 UTF-8，见第 3 部分）
"""
import json
import locale
import os
import sys
import tempfile
import unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))


def hexs(b):
    return b.hex(" ")


def main():
    s = "数据 ok"
    print(f"1) “{s}”：{len(s)} 个字符")
    for enc in ("utf-8", "gbk", "utf-16-le"):
        b = s.encode(enc)
        print(f"   {enc:<10}{len(b):>3} 字节  {hexs(b)}")
    try:
        "O(n²)".encode("gbk")
    except UnicodeEncodeError as e:
        print(f"   “O(n²)”用 GBK 编码：{type(e).__name__}，GBK 里没有上标 ²（位置 {e.start}）")

    print("\n2) 乱码：用错的编码去解码")
    u = "数据".encode("utf-8")
    print(f"   UTF-8 字节当成 GBK 读：{u.decode('gbk', errors='replace')!r}")
    g = "数据".encode("gbk")
    bad = g.decode("utf-8", errors="replace")
    print(f"   GBK 字节当成 UTF-8 读：{bad!r}（读不懂的字节都换成了 U+FFFD）")
    again = bad.encode("utf-8")
    print(f"   把它存成 UTF-8：{hexs(again)}")
    print(f"   再当成 GBK 读：{again.decode('gbk', errors='replace')!r}  ← 著名的“锟斤拷”")

    print("\n3) 这台机器的默认编码")
    print(f"   系统的区域编码 locale.getencoding() = {locale.getencoding()!r}（cp936 就是 GBK）")
    print(f"   open() 不写 encoding 时用 {locale.getpreferredencoding(False)!r}"
          f"（UTF-8 模式 = {sys.flags.utf8_mode}，为 0 时用上面那个）")
    d = tempfile.mkdtemp()
    p = os.path.join(d, "note.txt")
    with open(p, "w", encoding="utf-8") as f:
        f.write("学习率 0.001\n")
    try:
        with open(p, encoding="gbk") as f:     # 相当于在中文 Windows 上不写 encoding
            print(f"   UTF-8 写的文件用 GBK 读：{f.read()!r}")
    except UnicodeDecodeError as e:
        print(f"   UTF-8 写的文件用 GBK 读：{type(e).__name__}")
    print("   所以 open() 一律写上 encoding='utf-8'")

    print("\n4) BOM：Excel 存的 UTF-8 CSV 开头多 3 个字节")
    with open(p, "w", encoding="utf-8-sig") as f:
        f.write("id,text\n1,你好\n")
    raw = open(p, "rb").read()
    print(f"   文件开头：{hexs(raw[:6])}")
    head = open(p, encoding="utf-8").readline().rstrip("\n").split(",")
    print(f"   用 utf-8 读，第一列的名字是 {head[0]!r}，不等于 'id'：{head[0] != 'id'}")
    head = open(p, encoding="utf-8-sig").readline().rstrip("\n").split(",")
    print(f"   用 utf-8-sig 读：{head[0]!r}")
    os.remove(p)
    os.rmdir(d)

    print("\n5) 看起来一样，其实不一样")
    pairs = [("é", "e\u0301", "NFC"), ("ＡＩ１２３", "AI123", "NFKC"), ("a\u00a0b", "a b", "NFKC")]
    for a, b, form in pairs:
        na, nb = unicodedata.normalize(form, a), unicodedata.normalize(form, b)
        print(f"   {a!r} 和 {b!r}：长度 {len(a)} 和 {len(b)}，相等吗 {a == b}；{form} 规范化以后 {na == nb}")
    zh = "你好，世界！"
    print(f"   小心：NFKC 也会把中文的全角标点换掉：{zh!r} → {unicodedata.normalize('NFKC', zh)!r}")
    print(f"   零宽空格：'数据\\u200b' 显示出来就是“数据\u200b”，长度却是 {len('数据' + chr(0x200b))}")

    print("\n6) 本课程的段落数据集里有多少这样的字符")
    rows = [json.loads(line) for line in open(os.path.join(HERE, "data", "paragraphs.jsonl"), encoding="utf-8")]
    text = "".join(r["text"] for r in rows)
    fullwidth = lambda c: "\uff10" <= c <= "\uff19" or "\uff21" <= c <= "\uff3a" or "\uff41" <= c <= "\uff5a"
    checks = [("全角字母和数字", fullwidth), ("不换行空格 U+00A0", lambda c: c == "\u00a0"),
              ("零宽字符", lambda c: c in "\u200b\u200c\u200d\ufeff"), ("GBK 里没有的字符", lambda c: _not_gbk(c))]
    for name, test in checks:
        found = sorted({c for c in text if test(c)})
        n = sum(1 for r in rows if any(test(c) for c in r["text"]))
        show = " ".join(found[:12]) + (" …" if len(found) > 12 else "")
        print(f"   {name}：{n} 段{'，例如 ' + show if found else ''}")
    n = sum(1 for r in rows if unicodedata.normalize("NFC", r["text"]) != r["text"])
    print(f"   NFC 规范化以后会变的：{n} 段")
    print(f"   全部正文 {len(text)} 个字符，UTF-8 编码后 {len(text.encode('utf-8'))} 字节")


def _not_gbk(c):
    try:
        c.encode("gbk")
        return False
    except UnicodeEncodeError:
        return True


if __name__ == "__main__":
    main()
