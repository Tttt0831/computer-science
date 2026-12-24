#!/usr/bin/env bash
# 课程 02 第 1 章：Git 的数据模型。看 git 在 .git 里存了些什么。
# 运行：bash git_model.sh [数据另存为.json]
# 实验在临时目录里做，结束时自动删掉。作者和时间都是固定的，所以每次运行得到的哈希都一样；
# 也不读你自己的 git 配置（你的名字、邮箱不会出现在输出里）。
set -euo pipefail
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 PYTHONUTF8=1
export GIT_AUTHOR_NAME=Student GIT_AUTHOR_EMAIL=student@example.com
export GIT_COMMITTER_NAME=Student GIT_COMMITTER_EMAIL=student@example.com
HERE=$(cd "$(dirname "$0")" && pwd)
JSON_OUT=${1:+$(cd "$(dirname "$1")" && pwd)/$(basename "$1")}
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
cp "$HERE/blob_sha.py" "$HERE/show_object.py" "$HERE/git_graph.py" "$WORK/"
cd "$WORK"
show() { printf '$ %s\n' "$1"; eval "$1"; }
at() { export GIT_AUTHOR_DATE="$1 +0800" GIT_COMMITTER_DATE="$1 +0800"; }

echo "1) 一个文件，一个对象"
show 'git init -q -b main hello && cd hello'
show "printf 'hello\n' > hello.txt"
show 'git hash-object hello.txt'
show 'python ../blob_sha.py hello.txt'
show 'git add hello.txt'
show 'find .git/objects -type f'
show 'python ../show_object.py .git/objects/ce/013625030ba8dba906f756967f9e9ca394464a'
show 'git cat-file -t ce01362'
show 'git cat-file -p ce01362'
echo
echo "2) 内容一样，就是同一个对象"
show 'cp hello.txt copy.txt && git add copy.txt'
show 'git ls-files -s'
show 'find .git/objects -type f | wc -l'
show "printf 'hello!\n' > hello.txt && git hash-object hello.txt"
cd ..
echo
echo "3) 树与提交"
show 'git init -q -b main proj && cd proj'
printf '# 小项目\n' > README.md
printf "lr = 0.01\nprint('train', lr)\n" > train.py
mkdir data && printf 'cat\ndog\n' > data/labels.txt
at 1767578400
show "git add -A && git commit -q -m '初始版本' && git log --oneline"
show 'git cat-file -p HEAD'
show 'git cat-file -p HEAD^{tree}'
show 'git cat-file -p HEAD:data'
printf "lr = 0.03\nprint('train', lr)\n" > train.py
at 1767582000
show "git commit -q -am '调高学习率' && git cat-file -p HEAD"
show 'git ls-tree -r HEAD~1 && git ls-tree -r HEAD'
printf "print('eval')\n" > eval.py
at 1767585600
show "git add eval.py && git commit -q -m '加入评测脚本'"
show 'git log --oneline && git count-objects'
[ -n "$JSON_OUT" ] && python ../git_graph.py "$WORK/graph.json" > /dev/null
echo
echo "4) 三个区域：工作区、暂存区、仓库"
show "printf \"lr = 0.05\nprint('train', lr)\n\" > train.py && git status --short"
show 'git diff --name-only'
show 'git diff --staged --name-only'
show 'git add train.py && git status --short'
show 'git diff --name-only'
show 'git diff --staged --name-only'
show "echo '# 再改一行' >> train.py && git status --short"
show 'git ls-files -s train.py && git hash-object train.py'
show 'git restore --staged train.py && git status --short'
show 'git restore train.py && git status --short && echo 工作区干净'
echo
echo "5) 分支和 HEAD 都只是文件"
show 'cat .git/HEAD && cat .git/refs/heads/main'
show 'git branch exp && wc -c .git/refs/heads/exp'
show 'git switch -q exp && cat .git/HEAD'
printf "lr = 0.1\nprint('train', lr)\n" > train.py
at 1767589200
show "git commit -q -am '试一个更大的学习率' && git log --oneline --decorate --all"
show 'git switch -q --detach HEAD~2 && cat .git/HEAD && git status | head -1'
show 'git switch -q main && git branch'
if [ -n "$JSON_OUT" ]; then
  python ../git_graph.py "$WORK/graph2.json" > /dev/null
  python - "$WORK/graph.json" "$WORK/graph2.json" "$JSON_OUT" <<'EOF'
import json, sys
a, b = (json.load(open(p, encoding="utf-8")) for p in sys.argv[1:3])
json.dump({"model": a, "branch": b}, open(sys.argv[3], "w", encoding="utf-8"), ensure_ascii=False)
EOF
fi
