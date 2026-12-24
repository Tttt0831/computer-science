#!/usr/bin/env bash
# 课程 01 第 3 章：参数与帮助信息、把命令收进脚本。
# 在 Git Bash（Windows）或 Linux 的 bash 里运行：bash cli_demo.sh
# 每条命令先以“$ ”开头打印出来，下面是它的输出。实验在临时目录里做，结束时自动删掉。

export PYTHONUTF8=1 PYTHONUNBUFFERED=1 COLUMNS=80
HERE=$(cd "$(dirname "$0")" && pwd)
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
cp "$HERE/train_cli.py" "$HERE/run_experiment.sh" "$WORK/"
cd "$WORK" || exit 1

show() { printf '$ %s\n' "$1"; eval "$1" 2>&1; }

echo "1) 帮助信息和参数检查"
show 'python train_cli.py --help'
show 'python train_cli.py --lr abc; echo "退出码 $?"'
show 'python train_cli.py --lr -1; echo "退出码 $?"'
echo
echo "2) 同一个设置的四个来源"
show 'python train_cli.py --dry-run'
echo '{"lr": 0.01, "epochs": 10}' > exp.json
show 'cat exp.json'
show 'python train_cli.py --config exp.json --dry-run'
show 'TRAIN_EPOCHS=20 python train_cli.py --config exp.json --dry-run'
show 'TRAIN_EPOCHS=20 python train_cli.py --config exp.json --epochs 5 --dry-run'
echo
echo "3) 把命令收进脚本：run_experiment.sh"
show 'bash run_experiment.sh -h'
show 'bash run_experiment.sh -x; echo "退出码 $?"'
show 'bash run_experiment.sh -n lr01 -- --lr 0.01 --epochs 2'
show 'ls runs/*lr01'
show 'cat runs/*lr01/metrics.json; echo'
echo
echo "4) 失败的时候"
sleep 1                               # 让两次实验的时间戳不同
show 'bash run_experiment.sh -n bad -- --epochs 3 --fail-at 2; echo "退出码 $?"'
show 'ls runs'
show 'cat runs/*bad/metrics.json; echo'
