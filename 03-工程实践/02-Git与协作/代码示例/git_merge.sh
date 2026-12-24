#!/usr/bin/env bash
# 课程 02 第 2 章：提交图、快进合并、三方合并和冲突。
# 运行：bash git_merge.sh [提交图另存为.json]
# 在临时目录里做实验，结束时自动删掉。作者和时间是固定的，每次运行得到的哈希都一样；
# 不读你自己的 git 配置。
set -euo pipefail
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 PYTHONUTF8=1
export GIT_AUTHOR_NAME=Student GIT_AUTHOR_EMAIL=student@example.com
export GIT_COMMITTER_NAME=Student GIT_COMMITTER_EMAIL=student@example.com
HERE=$(cd "$(dirname "$0")" && pwd)
JSON_OUT=${1:+$(cd "$(dirname "$1")" && pwd)/$(basename "$1")}
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
cd "$WORK"
show() { printf '$ %s\n' "$1"; eval "$1" 2>&1 || echo "（退出码 $?）"; }
T=1767578400
tick() { T=$((T + 3600)); export GIT_AUTHOR_DATE="$T +0800" GIT_COMMITTER_DATE="$T +0800"; }
commit() { tick; git add -A; git commit -q -m "$1"; }
snap() { [ -z "$JSON_OUT" ] || python "$HERE/dag.py" "$JSON_OUT" "$@"; }
[ -z "$JSON_OUT" ] || rm -f "$JSON_OUT"

echo "1) 提交图"
git init -q -b main proj && cd proj
printf 'lr = 0.01\nbatch = 32\nepochs = 10\nmodel = "mlp"\nseed = 0\n' > config.py
printf 'from config import *\nprint("train", lr, epochs)\n' > train.py
commit '初始版本'
printf 'def augment(x):\n    return x\n' > aug.py
commit '加入数据增强'
git switch -q -c lr
sed -i 's/lr = 0.01/lr = 0.02/' config.py
commit '学习率改成 0.02'
git switch -q -c epochs main
sed -i 's/epochs = 10/epochs = 20/' config.py
commit '训练 20 轮'
printf 'import time\n' >> train.py
commit '记录每轮耗时'
git switch -q main
show 'git log --graph --oneline --all'
snap '提交图'
echo
echo "2) 快进合并"
show 'git merge lr'
show 'git log --oneline --decorate -1'
snap '快进合并'
echo
echo "3) 三方合并"
show 'git merge-base main epochs | cut -c1-7'
tick
show 'git merge -m "合并 epochs" epochs'
show 'git cat-file -p HEAD | head -3'
show 'cat config.py'
show 'git log --graph --oneline'
snap '三方合并'
echo
echo "4) 冲突"
git switch -q -c wide
sed -i -e 's/lr = 0.02/lr = 0.04/' -e 's/batch = 32/batch = 64/' config.py
commit 'batch 加到 64，学习率跟着调到 0.04'
git switch -q main
sed -i 's/lr = 0.02/lr = 0.01/' config.py
commit '学习率调回 0.01'
snap '冲突之前'
show 'git merge wide'
show 'git status --short'
show 'cat config.py'
show 'git ls-files -s config.py'
show 'git checkout --conflict=diff3 config.py && head -10 config.py'
echo "（手动改好：保留 batch = 64，学习率定为 0.03）"
printf 'lr = 0.03\nbatch = 64\nepochs = 20\nmodel = "mlp"\nseed = 0\n' > config.py
tick
show 'git add config.py && git commit -q --no-edit && git log --graph --oneline -3'
snap '解决冲突'
