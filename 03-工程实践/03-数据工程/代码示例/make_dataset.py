"""从本站的课件网页里抽出所有段落，做成本课程用的数据集 data/paragraphs.jsonl。
每一行是一个 JSON 对象：编号、课程大类、课程、第几章、小节标题、段落类型、正文。
运行：python make_dataset.py        （读 01、02 两个大类的章节页，原样保留抽出来的文字）
抽取时不做任何清洗：多余的空白、很短的碎片、重复的段落都留着，第 2 章再来处理。
"""
import glob
import json
import os
from html.parser import HTMLParser

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
CATEGORIES = {"01-计算机科学基础": "计算机科学基础", "02-PyTorch入门到进阶": "PyTorch"}
BLOCKS = {"p", "li", "td", "th", "summary", "figcaption"}
BOXES = {"key", "tip", "warn", "note", "def", "deep"}      # 带这些 class 的 div 也算一段
SKIP = {"pre", "script", "style", "svg", "button", "nav"}


class Extractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self.stack = []        # 打开的标签：(标签名, 是否是段落)
        self.bufs = []         # 正在收集的段落：[类型, 文字片段]
        self.skip = 0
        self.section = ""
        self.in_h2 = False
        self.out = []

    def handle_starttag(self, tag, attrs):
        if tag in ("br", "img", "hr", "meta", "link", "input"):
            return
        cls = (dict(attrs).get("class") or "").split()
        box = tag == "div" and BOXES & set(cls)
        is_block = tag in BLOCKS or bool(box)
        self.stack.append((tag, is_block))
        if tag in SKIP:
            self.skip += 1
        if tag == "h2":
            self.in_h2, self.section = True, ""
        if is_block and not self.skip:
            kind = sorted(box)[0] if box else (cls[0] if tag == "p" and cls else tag)
            self.bufs.append([kind, []])

    def handle_endtag(self, tag):
        while self.stack:
            t, is_block = self.stack.pop()
            if t in SKIP:
                self.skip -= 1
            if t == "h2":
                self.in_h2 = False
            if is_block and self.bufs and not self.skip:
                kind, parts = self.bufs.pop()
                text = "".join(parts)
                if text.strip():
                    self.out.append((self.section.strip(), kind, text))
            if t == tag:
                break

    def handle_data(self, data):
        if self.skip:
            return
        if self.in_h2:
            self.section += data
        if self.bufs:
            self.bufs[-1][1].append(data)


def main():
    rows = []
    for cat_dir, cat in CATEGORIES.items():
        pages = sorted(glob.glob(os.path.join(ROOT, cat_dir, "*", "chapter-*.html")))
        for page in pages:
            course = os.path.basename(os.path.dirname(page)).split("-", 1)[1]
            chapter = int(os.path.basename(page)[8:10])
            ex = Extractor()
            ex.feed(open(page, encoding="utf-8").read())
            for section, kind, text in ex.out:
                rows.append({"id": len(rows), "category": cat, "course": course,
                             "chapter": chapter, "section": section, "kind": kind, "text": text})
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "paragraphs.jsonl")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows)} 段，写入 data/paragraphs.jsonl，{os.path.getsize(out) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
