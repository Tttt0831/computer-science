"""从零写一个三方合并（diff3）。
base 是两个分支的共同祖先，ours 和 theirs 是两边各自改过的版本。
运行：python merge3.py base ours theirs   打印合并结果，有冲突时退出码为 1
      python merge3.py --check [out.json]  和 git merge-file 比较几个例子
"""
import json
import subprocess
import sys
import tempfile
from difflib import SequenceMatcher
from pathlib import Path


def matches(base, other):
    """base 的第 i 行 → other 里和它对上的行号（两边公共子序列上的行）。"""
    m = {}
    sm = SequenceMatcher(None, base, other, autojunk=False)
    for i, j, n in sm.get_matching_blocks():
        for k in range(n):
            m[i + k] = j + k
    return m


def resolve(b, a, t):
    """一个“不稳定块”：base 的一段 b，在两边分别变成了 a 和 t。"""
    if a == t:
        return ("both", a)           # 两边改成了一样的
    if a == b:
        return ("theirs", t)         # 只有 theirs 改了：用 theirs 的
    if t == b:
        return ("ours", a)           # 只有 ours 改了：用 ours 的
    return ("conflict", b, a, t)     # 两边都改了，改得还不一样：冲突


def merge3(base, ours, theirs):
    """把三个版本切成块：三边都一样的“稳定块”，和夹在中间的“不稳定块”。"""
    ma, mb = matches(base, ours), matches(base, theirs)

    def stable(i, a, b):             # base 第 i 行在两边都对上了，而且位置正好接上
        return ma.get(i) == a and mb.get(i) == b

    o = a = b = 0
    chunks = []
    while True:
        k = 0                        # 从这里开始，三边连续一样的有几行
        while o + k in ma and stable(o + k, a + k, b + k):
            k += 1
        if k:
            chunks.append(("same", base[o:o + k]))
            o, a, b = o + k, a + k, b + k
            continue
        # 找下一个三边都对得上的 base 行；中间这一段就是不稳定块
        nxt = next((i for i in range(o, len(base))
                    if i in ma and i in mb and ma[i] >= a and mb[i] >= b), None)
        if nxt is None:
            o2, a2, b2 = len(base), len(ours), len(theirs)
        else:
            o2, a2, b2 = nxt, ma[nxt], mb[nxt]
        if base[o:o2] or ours[a:a2] or theirs[b:b2]:
            chunks.append(resolve(base[o:o2], ours[a:a2], theirs[b:b2]))
        if nxt is None:
            return chunks
        o, a, b = o2, a2, b2


def render(chunks, ours="ours", theirs="theirs"):
    """拼回文本；冲突的地方写上和 git 一样的冲突标记。"""
    out = []
    for c in chunks:
        if c[0] != "conflict":
            out += c[1]
        else:
            out += [f"<<<<<<< {ours}\n", *c[2], "=======\n", *c[3],
                    f">>>>>>> {theirs}\n"]
    return "".join(out), sum(c[0] == "conflict" for c in chunks)


B = 'lr = 0.01\nbatch = 32\nepochs = 10\nmodel = "mlp"\nseed = 0\n'
CASES = [  # (说明, ours, theirs)
    ("两边改了不同的行", B.replace("0.01", "0.02"), B.replace("10", "20")),
    ("两边把同一行改成不同的值",
     B.replace("0.01", "0.02"), B.replace("0.01", "0.05")),
    ("两边把同一行改成一样的值",
     B.replace("0.01", "0.02"), B.replace("0.01", "0.02")),
    ("两边改了相邻的两行", B.replace("32", "64"), B.replace("10", "20")),
    ("一边删掉一行，另一边改了别处",
     B.replace("seed = 0\n", ""), B.replace("0.01", "0.02")),
    ("两边在同一个位置加了不同的行", B + "wd = 1e-4\n", B + "dropout = 0.1\n"),
    ("一边在开头加一行，一边在末尾加一行", "# 配置\n" + B, B + "wd = 1e-4\n"),
]


def width(s):
    return sum(2 if ord(c) > 0x2E7F else 1 for c in s)


def git_merge_file(d, ours, theirs):
    files = []
    for tag, text in (("ours", ours), ("base", B), ("theirs", theirs)):
        p = Path(d) / tag
        p.write_text(text, encoding="utf-8", newline="\n")
        files.append(str(p))
    labels = ["-L", "ours", "-L", "base", "-L", "theirs"]
    r = subprocess.run(["git", "merge-file", "-p", *labels, *files],
                       capture_output=True, text=True, encoding="utf-8")
    return r.stdout, r.returncode     # 退出码 = 冲突的个数


def check(json_out=None):
    """每个例子都让 git merge-file 也合并一次，比较两边的结果。"""
    same, rows = 0, []
    say = lambda n: "干净合并" if n == 0 else f"{n} 处冲突"
    with tempfile.TemporaryDirectory() as d:
        for name, ours, theirs in CASES:
            git_text, git_n = git_merge_file(d, ours, theirs)
            lines = (t.splitlines(True) for t in (B, ours, theirs))
            text, n = render(merge3(*lines))
            ok = text == git_text and n == git_n
            same += ok
            rows.append({"name": name, "ours": ours, "theirs": theirs,
                         "merged": text, "conflicts": n})
            print(name + " " * (34 - width(name)), f"merge3：{say(n)}   "
                  f"git：{say(git_n)}   {'结果相同' if ok else '结果不同'}")
    print(f"{same}/{len(CASES)} 个例子的合并结果和 git merge-file 逐字节相同")
    if json_out:
        with open(json_out, "w", encoding="utf-8") as f:
            json.dump({"base": B, "cases": rows}, f, ensure_ascii=False)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--check"]:
        check(*sys.argv[2:3])
    else:
        texts = [Path(p).read_text(encoding="utf-8").splitlines(True)
                 for p in sys.argv[1:4]]
        text, n = render(merge3(*texts))
        sys.stdout.write(text)
        sys.exit(1 if n else 0)
