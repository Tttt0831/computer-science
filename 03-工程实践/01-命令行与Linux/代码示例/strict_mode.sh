#!/usr/bin/env bash
# 课程 01 第 3 章：出错就停。
# 在 Git Bash（Windows）或 Linux 的 bash 里运行：bash strict_mode.sh
# 每一部分先打印一个小脚本，再运行它，看它出错以后做了什么。实验在临时目录里做，结束时自动删掉。

export PYTHONUTF8=1 PYTHONUNBUFFERED=1
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
cd "$WORK" || exit 1

# 一个会失败的“训练”：打印一行，报错，退出码 1
cat > train.py <<'EOF'
import sys
print("训练中……")
sys.exit("错误：显存不足")
EOF
mkdir runs
printf 'step=1 loss=2.31\nstep=2 loss=2.10\n' > clean.log

run() {   # 打印脚本内容，运行它，报告退出码
  echo "\$ cat $1"
  cat "$1"
  echo "\$ bash $1; echo \"退出码 \$?\""
  bash "$1" 2>&1
  echo "退出码 $?"
}

echo "1) 默认：出错了也接着跑"
cat > v1.sh <<'EOF'
cd data_typo                     # 目录名打错了
python train.py                  # 训练失败
echo "训练完成，开始评测"
EOF
run v1.sh
echo
echo "2) set -e：哪一条失败就停在哪"
cat > v2.sh <<'EOF'
set -e
trap 'echo "第 $LINENO 行出错，脚本停止" >&2' ERR
python train.py
echo "训练完成，开始评测"
EOF
run v2.sh
echo
echo "3) pipefail：管道里任何一级失败都算失败"
cat > v3.sh <<'EOF'
set -e
python train.py 2>&1 | tee train.log
echo "管道的退出码是 tee 的，训练失败被吞掉了"
set -o pipefail
python train.py 2>&1 | tee train.log
echo "这一行不会出现"
EOF
run v3.sh
echo
echo "4) set -u：用到没有定义的变量就停"
cat > v4.sh <<'EOF'
OUT_DIR=runs/exp1
echo rm -rf "$OUTDIR/"            # 变量名少了下划线
set -u
echo rm -rf "$OUTDIR/"
EOF
run v4.sh
echo
echo "5) set -e 的两个例外"
cat > v5.sh <<'EOF'
set -euo pipefail
check() { false; echo "check 里 false 之后还在执行"; }
if check; then echo "if 认为 check 成功了"; fi
n=$(grep -c ERROR clean.log || true)
echo "日志里有 $n 个 ERROR"
n=$(grep -c ERROR clean.log)
echo "这一行不会出现"
EOF
run v5.sh
