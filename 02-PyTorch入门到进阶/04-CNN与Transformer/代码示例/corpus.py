"""第 3 章的训练语料：这套课程自己的中文正文。
从 01-计算机科学基础 和 02-PyTorch入门到进阶 阶段 01-03 的章节页面里取出 <main> 中的文字，
去掉代码块、脚本和 HTML 标签。所有文件都在本地，不需要下载。
第一次运行时把结果存成 data/course_text.txt，之后都读这个快照：页面以后再修改，实验结果也不变。"""
import html
import re
from pathlib import Path

SITE = Path(__file__).resolve().parents[3]          # computer science/
SNAPSHOT = Path(__file__).resolve().parents[2] / "data" / "course_text.txt"


def page_text(path):
    s = path.read_text(encoding="utf-8")
    s = re.sub(r"<script.*?</script>|<style.*?</style>|<pre.*?</pre>", "", s, flags=re.S)
    m = re.search(r"<main.*?</main>", s, re.S)
    s = m.group(0) if m else s
    s = re.sub(r"<(p|li|h[1-6]|div|tr|summary)[ >]", "\n<", s)      # 块级元素换行
    t = html.unescape(re.sub(r"<[^>]+>", "", s))
    t = re.sub(r"[ \t\u00a0]+", " ", t)
    lines = [ln.strip() for ln in t.split("\n")]
    keep = lambda ln: len(ln) >= 8 and "节交互：" not in ln                 # 丢掉碎片（按钮、标签、章节信息条）
    return "\n".join(ln for ln in lines if keep(ln))


def load_corpus():
    if SNAPSHOT.exists():
        return SNAPSHOT.read_text(encoding="utf-8")
    files = sorted(SITE.glob("01-计算机科学基础/*/chapter-*.html")) + \
            sorted(f for d in ["01", "02", "03"] for f in SITE.glob(f"02-PyTorch入门到进阶/{d}-*/chapter-*.html"))
    text = "\n".join(page_text(f) for f in files)
    SNAPSHOT.write_text(text, encoding="utf-8")
    print(f"从 {len(files)} 个章节页面生成语料快照 {SNAPSHOT.name}")
    return text


if __name__ == "__main__":
    text = load_corpus()
    print(f"{len(text):,} 个字符，{len(set(text))} 种不同的字符")
    print(text[:200])
