#!/usr/bin/env bash
# 课程 02 第 3 章：用 commit-msg 钩子在提交前检查提交说明。
# 运行：bash git_hooks.sh
# 在临时目录里做实验，结束时自动删掉。作者和时间是固定的；不读你自己的 git 配置。
set -euo pipefail
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 PYTHONUTF8=1
export GIT_AUTHOR_NAME=Student GIT_AUTHOR_EMAIL=student@example.com
export GIT_COMMITTER_NAME=Student GIT_COMMITTER_EMAIL=student@example.com
export GIT_AUTHOR_DATE="1767578400 +0800" GIT_COMMITTER_DATE="1767578400 +0800"
HERE=$(cd "$(dirname "$0")" && pwd)
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
cp "$HERE/commit_msg_check.py" "$WORK/"
cd "$WORK"
show() { printf '$ %s\n' "$1"; eval "$1" 2>&1 || echo "（退出码 $?）"; }

git init -q -b main proj && cd proj
printf 'def evaluate(data):\n    return sum(data) / len(data)\n' > eval.py
git add eval.py

echo "1) 装上钩子：每次提交前，git 先把说明交给它检查"
printf '#!/bin/sh\nexec python "%s" "$1"\n' "$WORK/commit_msg_check.py" > .git/hooks/commit-msg
chmod +x .git/hooks/commit-msg
show 'ls .git/hooks | grep -v sample'
echo
echo "2) 不合格的说明被拦下来"
show "git commit -q -m '修改'"
show "git commit -q -m '修复评测脚本在数据集为空时会除以零导致崩溃的问题。'"
echo
echo "3) 合格的说明：一行简短的标题，空一行，正文说明为什么"
show "git commit -q -F - <<'MSG'
评测脚本：空数据集不再除以零

空的验证集会让 evaluate() 抛出 ZeroDivisionError，整个训练
在最后一步崩溃。现在空数据集返回 0.0，并打印一条警告。
MSG"
show 'git log --format="%h %s%n%n%b"'
