#!/usr/bin/env bash
# 课程 02 第 3 章：版本号与发布。用标签标记版本，按提交说明算出下一个版本号。
# 运行：bash git_release.sh
# 在临时目录里做实验，结束时自动删掉。作者和时间是固定的；不读你自己的 git 配置。
set -euo pipefail
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 PYTHONUTF8=1
export GIT_AUTHOR_NAME=Student GIT_AUTHOR_EMAIL=student@example.com
export GIT_COMMITTER_NAME=Student GIT_COMMITTER_EMAIL=student@example.com
HERE=$(cd "$(dirname "$0")" && pwd)
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
cp "$HERE/next_version.py" "$WORK/"
cd "$WORK"
show() { printf '$ %s\n' "$1"; eval "$1" 2>&1 || echo "（退出码 $?）"; }
T=1767578400
tick() { T=$((T + 3600)); export GIT_AUTHOR_DATE="$T +0800" GIT_COMMITTER_DATE="$T +0800"; }
commit() { tick; echo "$1" >> CHANGES.txt; git add -A; git commit -q -m "$1"; }

git init -q -b main proj && cd proj
commit 'feat: 第一个能用的版本'
tick
echo "1) 给一个提交打上版本标签"
show "git tag -a v1.0.0 -m '第一个正式版本'"
show 'git tag -l && git describe'
echo
echo "2) 之后又有几个提交"
commit 'fix: 空数据集不再除以零'
commit 'docs: 补充安装说明'
show 'git describe'
show 'python ../next_version.py'
echo
echo "3) 加了一个新功能"
commit 'feat: 支持早停'
show 'python ../next_version.py'
tick
show "git tag -a v1.1.0 -m 'v1.1.0' && git describe"
echo
echo "4) 一个不兼容的改动"
commit 'feat!: 配置文件从 INI 改成 YAML'
commit 'fix: 日志里的时间改用 UTC'
show 'python ../next_version.py'
show 'git log --oneline --decorate'
