"""把提交图存成 JSON（网页画图用）：每个提交的哈希、父提交和说明，分支和 HEAD 在哪。
在仓库目录里运行：python dag.py 输出.json 步骤名 [额外要画的提交...]
结果追加到输出文件的 JSON 数组里，所以一个实验可以存下好几步。"""
import json
import os
import subprocess
import sys


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True,
                          encoding="utf-8").stdout


out, step, extra = sys.argv[1], sys.argv[2], sys.argv[3:]
commits = []
fmt = "--format=%H %P%x09%s"
log = git("log", "--all", *extra, "--topo-order", "--reverse", fmt)
for line in log.splitlines():
    ids, msg = line.split("\t", 1)
    sha, *parents = ids.split()
    commits.append({"sha": sha, "parents": parents, "msg": msg})
refs = {}                       # 本地分支，以及远程跟踪分支（如 origin/main）
for line in git("for-each-ref", "--format=%(refname) %(refname:short) %(objectname)",
                "refs/heads", "refs/remotes").splitlines():
    full, short, sha = line.split()
    if not full.endswith("/HEAD"):
        refs[short] = sha
head = (git("symbolic-ref", "-q", "--short", "HEAD").strip()
        or git("rev-parse", "HEAD").strip())
data = json.load(open(out, encoding="utf-8")) if os.path.exists(out) else []
data.append({"step": step, "commits": commits, "refs": refs, "head": head})
with open(out, "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False)
