"""第 3 章的语料，按 UTF-8 字节切成词元（词表只有 256 个）。两部分：
1) 本站自己的课件正文和配套代码：01-计算机科学基础、02-PyTorch入门到进阶、
   03-工程实践 01–04 的章节页面（去掉代码块、脚本和标签）和“代码示例”目录
2) Python 标准库的源代码（不含测试、IDLE、tkinter 等），让语料大到
   最大的实验也只需要把数据看几遍
每 20 篇留 1 篇做验证集。第一次运行时生成快照 data/corpus.txt.gz，
之后都读快照：页面以后再修改、换一个 Python 版本，实验结果也不变。"""
import gzip
import html
import re
import sysconfig
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SITE = HERE.parents[2]                                   # computer science/
SNAP = HERE / "data" / "corpus.txt.gz"
SEP = "\n\x1e\n"                                         # 篇与篇之间的分隔符
COURSES = ["01-计算机科学基础", "02-PyTorch入门到进阶", "03-工程实践/01-*",
           "03-工程实践/02-*", "03-工程实践/03-*", "03-工程实践/04-*"]
SKIP = {"test", "tests", "idlelib", "lib2to3", "tkinter", "turtledemo",
        "site-packages"}


def page_text(path):
    s = path.read_text(encoding="utf-8")
    s = re.sub(r"<script.*?</script>|<style.*?</style>|<pre.*?</pre>", "", s,
               flags=re.S)
    m = re.search(r"<main.*?</main>", s, re.S)
    s = m.group(0) if m else s
    s = re.sub(r"<(p|li|h[1-6]|div|tr|summary)[ >]", "\n<", s)
    t = html.unescape(re.sub(r"<[^>]+>", "", s))
    t = re.sub(r"[ \t\u00a0]+", " ", t)
    return "\n".join(ln.strip() for ln in t.split("\n") if len(ln.strip()) >= 8)


def documents():
    docs = []
    for pat in COURSES:
        for d in sorted(SITE.glob(pat)):
            pages = sorted(d.rglob("chapter-*.html")) + sorted(d.rglob("lab.html"))
            code = sorted(p for p in d.rglob("代码示例/**/*.py")
                          if "__pycache__" not in p.parts)
            docs += [page_text(p) for p in pages]
            docs += [p.read_text(encoding="utf-8") for p in code]
    lib = Path(sysconfig.get_paths()["stdlib"])
    for p in sorted(lib.rglob("*.py"), key=lambda p: p.relative_to(lib).as_posix()):
        if not SKIP & set(p.relative_to(lib).parts):
            docs.append(p.read_text(encoding="utf-8", errors="replace"))
    return [x for x in docs if x.strip()]


def load_text():
    if not SNAP.exists():
        SNAP.parent.mkdir(exist_ok=True)
        with gzip.open(SNAP, "wt", encoding="utf-8", newline="\n") as f:
            f.write(SEP.join(documents()))
    with gzip.open(SNAP, "rt", encoding="utf-8", newline="\n") as f:
        return f.read()


def load():
    """返回 (训练字节, 验证字节)，都是 uint8 数组。"""
    docs = load_text().split(SEP)
    enc = lambda ds: np.frombuffer(SEP.join(ds).encode("utf-8"), dtype=np.uint8)
    train = [d for i, d in enumerate(docs) if i % 20 != 19]
    val = [d for i, d in enumerate(docs) if i % 20 == 19]
    return enc(train), enc(val)


if __name__ == "__main__":
    tr, va = load()
    docs = load_text().split(SEP)
    print(f"{len(docs)} 篇，训练 {len(tr):,} 字节，验证 {len(va):,} 字节")
    lead = np.mean((tr >= 0xE0) & (tr < 0xF0))             # 三字节字符的首字节
    print(f"汉字（三字节字符）约占 {3 * lead:.0%} 的字节，"
          "其余主要是英文、代码和标点")
