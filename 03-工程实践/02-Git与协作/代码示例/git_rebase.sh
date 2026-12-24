#!/usr/bin/env bash
# 课程 02 第 2 章：变基。把一个分支上的提交搬到新的起点上，再把两个小提交压成一个。
# 运行：bash git_rebase.sh [提交图另存为.json]
# 在临时目录里做实验，结束时自动删掉。作者和时间是固定的；不读你自己的 git 配置。
set -euo pipefail
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 PYTHONUTF8=1
export GIT_AUTHOR_NAME=Student GIT_AUTHOR_EMAIL=student@example.com
export GIT_COMMITTER_NAME=Student GIT_COMMITTER_EMAIL=student@example.com
HERE=$(cd "$(dirname "$0")" && pwd)
JSON_OUT=${1:+$(cd "$(dirname "$1")" && pwd)/$(basename "$1")}
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
cd "$WORK"
# 变基的进度用回车符覆盖同一行，这里只留下最后的那条消息
show() { printf '$ %s\n' "$1"; { eval "$1" 2>&1 || echo "（退出码 $?）"; } | sed 's/.*\r//'; }
T=1767578400
tick() { T=$((T + 3600)); export GIT_AUTHOR_DATE="$T +0800" GIT_COMMITTER_DATE="$T +0800"; }
commit() { tick; git add -A; git commit -q -m "$1"; }
snap() { [ -z "$JSON_OUT" ] || python "$HERE/dag.py" "$JSON_OUT" "$@"; }
[ -z "$JSON_OUT" ] || rm -f "$JSON_OUT"

echo "1) 变基之前：两条线分开了"
git init -q -b main proj && cd proj
printf 'lr = 0.01\nepochs = 10\n' > config.py
printf 'from config import *\nfor epoch in range(epochs):\n    pass\n' > train.py
commit '初始版本'
git switch -q -c feature
printf '    if stop(): break\n' >> train.py
commit '加入早停'
printf 'patience = 3\n' >> config.py
commit '早停的耐心值可以配置'
git switch -q main
printf '# 小项目\n' > README.md
commit '加入说明文件'
show 'git log --graph --oneline --all'
snap '变基之前'
echo
echo "2) 变基：把 feature 上的提交搬到 main 的最新提交后面"
tick
show 'git switch -q feature && git rebase main'
show 'git log --graph --oneline --all'
show 'git range-diff -s main ORIG_HEAD feature'
show 'git cat-file -t ORIG_HEAD'
snap '变基之后' ORIG_HEAD
show 'git switch -q main && git merge --ff-only feature'
show 'git log --oneline'
snap '快进到 main'
echo
echo "3) 交互式变基：把两个小提交压成一个"
printf 'warmup = 100\n' >> config.py
commit '加入学习率预热'
sed -i 's/warmup = 100/warmup = 500/' config.py
commit '预热步数写错了，改成 500'
show 'git log --oneline -3'
tick
show "GIT_SEQUENCE_EDITOR=\"sed -i '2s/^pick/fixup/'\" git rebase -i HEAD~2"
show 'git log --oneline -3'
show 'tail -1 config.py && git show --format= --stat HEAD'
