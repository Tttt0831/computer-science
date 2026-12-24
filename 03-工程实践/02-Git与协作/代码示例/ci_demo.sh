#!/usr/bin/env bash
# 课程 02 第 3 章：持续集成。两个分支各自的测试都通过，合起来却失败了。
# 运行：bash ci_demo.sh [CI 结果另存为.json]
# 在临时目录里做实验，结束时自动删掉。作者和时间是固定的；不读你自己的 git 配置。
set -euo pipefail
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 PYTHONUTF8=1
export GIT_AUTHOR_NAME=Student GIT_AUTHOR_EMAIL=student@example.com
export GIT_COMMITTER_NAME=Student GIT_COMMITTER_EMAIL=student@example.com
HERE=$(cd "$(dirname "$0")" && pwd)
if [ -n "${1:-}" ]; then
  export MINI_CI_JSON="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
  rm -f "$MINI_CI_JSON"
fi
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
cp "$HERE/mini_ci.py" "$WORK/"
cd "$WORK"
show() { printf '$ %s\n' "$1"; eval "$1" 2>&1 || echo "（退出码 $?）"; }
T=1767578400
commit() { T=$((T + 3600)); export GIT_AUTHOR_DATE="$T +0800" GIT_COMMITTER_DATE="$T +0800"
           git add -A; git commit -q -m "$1"; }

git init -q -b main proj && cd proj
printf 'lr = 0.01\nepochs = 10\n' > config.py
cat > train.py <<'PY'
import config


def describe():
    return f"lr={config.lr}, epochs={config.epochs}"
PY
cat > test_train.py <<'PY'
import unittest

import train


class TestTrain(unittest.TestCase):
    def test_describe(self):
        self.assertIn("epochs=10", train.describe())
PY
commit '初始版本'

git switch -q -c rename                       # alice：把 lr 改名
sed -i 's/^lr = /learning_rate = /' config.py
sed -i 's/lr={config.lr}/learning_rate={config.learning_rate}/' train.py
commit '把 lr 改名为 learning_rate'

git switch -q -c warmup main                  # bob：加学习率预热，用到了 config.lr
cat > warmup.py <<'PY'
import config


def warmup_lr(step, total=100):
    """前 total 步，学习率从 0 线性升到 config.lr。"""
    return config.lr * min(1.0, step / total)
PY
cat > test_warmup.py <<'PY'
import unittest

import warmup


class TestWarmup(unittest.TestCase):
    def test_half_way(self):
        self.assertAlmostEqual(warmup.warmup_lr(50), 0.005)
PY
commit '加入学习率预热'

git switch -q -c quick-fix main               # 有人顺手改了一下，少打了一个括号
sed -i 's/return f"lr={config.lr}, epochs={config.epochs}"/return (f"lr={config.lr}"/' train.py
commit '顺手改一下'
git switch -q main

echo "1) 每个分支单独跑一遍 CI"
show 'python ../mini_ci.py main rename warmup quick-fix'
echo
echo "2) rename 合进 main 以后：warmup 单独测是绿的，和 main 合起来测是红的"
show 'git merge -q rename && python ../mini_ci.py main warmup'
show 'git switch -q -c preview main && git merge --no-edit warmup'
show 'python ../mini_ci.py preview'
echo
echo "3) bob 跟上 main、改用新名字，再测"
git switch -q warmup
show 'git rebase -q main && grep -n "config\." warmup.py'
sed -i 's/config\.lr/config.learning_rate/' warmup.py
commit '预热改用 learning_rate'
show 'git switch -q preview && git reset -q --hard main && git merge -q --no-edit warmup'
show 'python ../mini_ci.py preview'
