#!/usr/bin/env bash
# 跑一次实验：建一个带时间戳的目录，记下参数和代码版本，训练，日志同时写到屏幕和文件。
# 这是第 3 章“从一行命令到一个脚本”的最后一版。用法：bash run_experiment.sh -h
set -euo pipefail

usage() {
  cat <<'EOF'
用法：run_experiment.sh [-n 名字] [-r 结果目录] [-h] [-- 传给 train_cli.py 的参数]
  -n 名字    实验名，默认 exp
  -r 目录    结果放在哪，默认 runs
  -h         显示这段帮助
例子：run_experiment.sh -n lr01 -- --lr 0.1 --epochs 5
EOF
}

NAME=exp
ROOT=runs
while getopts "n:r:h" opt; do
  case $opt in
    n) NAME=$OPTARG ;;
    r) ROOT=$OPTARG ;;
    h) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
  esac
done
shift $((OPTIND - 1))                 # 剩下的参数原样交给 train_cli.py

HERE=$(cd "$(dirname "$0")" && pwd)   # 脚本自己所在的目录，和当前目录无关
RUN="$ROOT/$(date +%Y%m%d-%H%M%S)-$NAME"
mkdir -p "$RUN"
log() { echo "[$(date +%H:%M:%S)] $*" >&2; }
trap 'log "失败（退出码 $?），日志在 $RUN/train.log"' ERR

log "实验目录 $RUN"
echo "$*" > "$RUN/args.txt"
git -C "$HERE" rev-parse --short HEAD > "$RUN/commit.txt" 2>/dev/null \
  || echo "（不在 git 仓库里）" > "$RUN/commit.txt"
python "$HERE/train_cli.py" --out "$RUN" "$@" 2>&1 | tee "$RUN/train.log"
log "完成，结果在 $RUN/metrics.json"
