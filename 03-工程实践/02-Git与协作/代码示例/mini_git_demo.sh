#!/usr/bin/env bash
# 课程 02 第 1 章：用 mini_git.py 建一个仓库，再让真正的 git 来读它。
# 运行：bash mini_git_demo.sh [数据另存为.json]
# 实验在临时目录里做，结束时自动删掉；不读你自己的 git 配置。
set -euo pipefail
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 PYTHONUTF8=1
HERE=$(cd "$(dirname "$0")" && pwd)
JSON_OUT=${1:+$(cd "$(dirname "$1")" && pwd)/$(basename "$1")}
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
cp "$HERE/mini_git.py" "$WORK/"
mkdir "$WORK/proj" && cd "$WORK/proj"
show() { printf '$ %s\n' "$1"; eval "$1"; }
snap() {   # 记下此刻 .git 里有哪些文件（网页可视化用）
  [ -n "$JSON_OUT" ] && { printf '%s\t' "$1"; find .git -type f | sort | tr '\n' ' '; echo; } >> "$WORK/snaps.tsv"
  return 0
}
MG="python ../mini_git.py"

echo "1) 对象：和 git 算出的哈希一样"
show "$MG init"; snap "init"
show "find .git"
printf '# 小项目\n' > README.md
printf "lr = 0.01\nprint('train', lr)\n" > train.py
mkdir data && printf 'cat\ndog\n' > data/labels.txt
show "$MG hash-object train.py"
show "git hash-object train.py"
echo
echo "2) 树和提交"
show "$MG write-tree"; snap "write-tree"
show "$MG cat-file \$($MG write-tree)"
show "$MG commit '初始版本' 1767578400"; snap "commit 1"
show "cat .git/HEAD .git/refs/heads/main"
printf "lr = 0.03\nprint('train', lr)\n" > train.py
show "$MG commit '调高学习率' 1767582000"; snap "commit 2"
show "$MG log"
show "find .git/objects -type f | wc -l"
echo
echo "3) 让真正的 git 来读"
show "git log --oneline"
show "git cat-file -p HEAD"
show "git ls-tree -r HEAD"
show "git fsck --full && echo fsck 没有发现问题"
echo
echo "4) 分支与检出"
show "$MG branch exp"; snap "branch exp"
show "ls .git/refs/heads"
show "$MG checkout \$(git rev-parse HEAD~1)"
show "cat train.py"
show "git show HEAD~1:train.py"
if [ -n "$JSON_OUT" ]; then
  python - "$WORK/snaps.tsv" "$JSON_OUT" <<'EOF'
import json, sys
rows = []
for line in open(sys.argv[1], encoding="utf-8"):
    step, files = line.rstrip("\n").split("\t")
    rows.append({"step": step, "files": files.split()})
json.dump(rows, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False)
EOF
fi
