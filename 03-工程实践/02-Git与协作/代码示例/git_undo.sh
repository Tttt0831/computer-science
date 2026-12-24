#!/usr/bin/env bash
# 课程 02 第 2 章：撤销。revert 加一个反向的提交；reset 移动分支；reflog 找回“丢掉”的提交。
# 运行：bash git_undo.sh [三种 reset 的结果另存为.json]
# 在临时目录里做实验，结束时自动删掉。作者和时间是固定的；不读你自己的 git 配置。
set -euo pipefail
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 PYTHONUTF8=1
export GIT_AUTHOR_NAME=Student GIT_AUTHOR_EMAIL=student@example.com
export GIT_COMMITTER_NAME=Student GIT_COMMITTER_EMAIL=student@example.com
JSON_OUT=${1:+$(cd "$(dirname "$1")" && pwd)/$(basename "$1")}
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
cd "$WORK"
show() { printf '$ %s\n' "$1"; eval "$1" 2>&1 || echo "（退出码 $?）"; }
T=1767578400
tick() { T=$((T + 3600)); export GIT_AUTHOR_DATE="$T +0800" GIT_COMMITTER_DATE="$T +0800"; }
commit() { tick; git add -A; git commit -q -m "$1"; }

echo "1) revert：加一个反向的提交，历史不动"
git init -q -b main proj && cd proj
printf 'lr = 0.01\nepochs = 10\nmodel = "mlp"\nbatch = 32\n' > config.py
commit '初始版本'
sed -i 's/lr = 0.01/lr = 0.1/' config.py
commit '学习率改成 0.1'
printf 'print("eval")\n' > eval.py
commit '加入评测脚本'
sed -i 's/batch = 32/batch = 64/' config.py
commit 'batch 改成 64'
show 'git log --oneline'
tick
show 'git revert --no-edit HEAD~2'
show 'git log --oneline'
show 'cat config.py'
echo
echo "2) reset 的三种模式：分支往回退一步，暂存区和工作区跟不跟着变"
TOP=$(git rev-parse HEAD)
cd ..
rows=()
for mode in soft mixed hard; do
  git clone -q proj "$mode" && cd "$mode"     # 每种模式在仓库的一份副本里试
  show "git reset --$mode HEAD~1"
  show 'git log --oneline -1 && git status --short && grep lr config.py'
  idx=$(git ls-files -s config.py | cut -c8-14)
  rows+=("{\"mode\": \"$mode\", \"head\": \"$(git rev-parse --short HEAD)\", \
\"index\": \"$idx\", \"work\": \"$(git hash-object config.py | cut -c1-7)\", \
\"status\": \"$(git status --short | tr '\n' ';')\"}")
  cd ..
done
if [ -n "$JSON_OUT" ]; then
  top=$(git -C proj rev-parse --short "$TOP")
  topblob=$(git -C proj rev-parse --short "$TOP:config.py")
  prev=$(git -C proj rev-parse --short "$TOP~1:config.py")
  { printf '{"top": "%s", "topblob": "%s", "prevblob": "%s", "rows": [' "$top" "$topblob" "$prev"
    (IFS=,; printf '%s' "${rows[*]}"); printf ']}\n'; } > "$JSON_OUT"
fi
echo
echo "3) reflog：reset --hard 丢掉的提交还能找回来"
cd proj
show 'git reset --hard HEAD~2'
show 'git log --oneline'
show 'git reflog -4'
show 'git reset --hard HEAD@{1}'
show 'git log --oneline -2'
