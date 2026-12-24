"""读出当前仓库里所有提交、树和文件对象之间的关系，存成 JSON（网页可视化用）。
只用 git 的底层命令：rev-list、cat-file。在仓库目录里运行：python git_graph.py 输出.json"""
import json
import subprocess
import sys


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, encoding="utf-8",
                          check=True).stdout


def tree(sha, objs):
    """递归读一棵树，返回它的各项；所有对象记进 objs。"""
    items = []
    for line in git("cat-file", "-p", sha).splitlines():
        meta, name = line.split("\t", 1)
        mode, kind, child = meta.split()
        items.append({"name": name, "type": kind, "sha": child})
        if kind == "tree":
            objs[child] = {"type": "tree", "items": tree(child, objs)}
        else:
            objs[child] = {"type": "blob", "text": git("cat-file", "-p", child)[:60]}
    return items


objs, commits = {}, []
for sha in reversed(git("rev-list", "--all", "--topo-order").split()):
    body = git("cat-file", "-p", sha)
    head, msg = body.split("\n\n", 1)
    fields = [line.split(" ", 1) for line in head.splitlines()]
    t = next(v for k, v in fields if k == "tree")
    objs[t] = {"type": "tree", "items": tree(t, objs)}
    commits.append({"sha": sha, "tree": t, "msg": msg.strip(),
                    "parents": [v for k, v in fields if k == "parent"]})
refs = dict(line.split(" ", 1)[::-1] for line in git("show-ref").splitlines())
json.dump({"commits": commits, "objects": objs, "refs": refs,
           "head": git("symbolic-ref", "-q", "HEAD").strip()},
          open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False)
print(f"{len(commits)} 个提交，{len(objs)} 个树和文件对象")
