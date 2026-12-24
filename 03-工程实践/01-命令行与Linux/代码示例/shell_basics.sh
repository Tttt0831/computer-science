#!/usr/bin/env bash
# 课程 01 第 1 章：shell 是怎样执行命令的。
# 在 Git Bash（Windows）或 Linux 的 bash 里运行：bash shell_basics.sh
# 每条命令先以“$ ”开头打印出来，下面是它的输出。实验在一个临时目录里做，结束时自动删掉。
# 加一个文件名参数（bash shell_basics.sh data.json），会把网页可视化用的数据另存一份。

export PYTHONUTF8=1          # 让 Windows 上的 Python 用 UTF-8 输出中文
export PYTHONUNBUFFERED=1    # 让 Python 的输出立刻写出，和 shell 自己的输出保持先后顺序
HERE=$(cd "$(dirname "$0")" && pwd)
JSON_OUT=${1:+$(cd "$(dirname "$1")" && pwd)/$(basename "$1")}
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
cp "$HERE/show_argv.py" "$HERE/noisy.py" "$WORK/"
cd "$WORK" || exit 1
python "$HERE/make_log.py" train.log > /dev/null
touch a.txt b.txt "train log.txt"

show() { printf '$ %s\n' "$1"; eval "$1"; }      # 先打印命令，再执行它
home() { sed "s|$HOME|~|g"; }                     # 输出里的用户主目录显示成 ~

echo "1) 命令从哪里来"
show 'type cd echo ls git'
echo '$ which -a python'
which -a python | home
echo '$ echo "$PATH" | tr ":" "\n" | head -4'
echo "$PATH" | tr ":" "\n" | head -4 | home
echo
echo "2) 一行命令怎样切成参数"
show 'f="train log.txt"'
show 'python show_argv.py $f'
show 'python show_argv.py "$f"'
show 'python show_argv.py *.txt'
show "python show_argv.py '*.txt'"
show 'python show_argv.py *.csv'
show 'empty=""'
show 'python show_argv.py $empty end'
show 'python show_argv.py "$empty" end'
show 'python show_argv.py lr=3e-4 "a b" c\ d'
echo
echo "3) 标准输出、标准错误和重定向"
show 'python noisy.py'
show 'python noisy.py > out.txt'
show 'cat out.txt'
show 'python noisy.py 2> err.txt'
show 'cat err.txt'
show 'python noisy.py > all.txt 2>&1'
show 'cat all.txt'
show 'python noisy.py 2>&1 > all2.txt'
show 'cat all2.txt'
show 'python noisy.py >> out.txt 2>/dev/null'
show 'cat out.txt'
echo
echo "4) 管道：把小工具串起来"
show 'wc -l train.log'
show 'head -3 train.log'
show 'grep -c WARN train.log'
show "grep ERROR train.log | cut -d' ' -f4- | sort | uniq -c | sort -rn"
show "grep -o 'val_loss=[0-9.]*' train.log | cut -d= -f2 | sort -n | head -1"
echo "# 管道每一级之后还剩几行："
P0='cat train.log'
P1="$P0 | grep -o 'val_loss=[0-9.]*'"
P2="$P1 | cut -d= -f2"
P3="$P2 | sort -n"
P4="$P3 | head -1"
i=0
for p in "$P0" "$P1" "$P2" "$P3" "$P4"; do
  eval "$p" > "stage$i.txt"
  printf '%5d 行  %s\n' "$(wc -l < "stage$i.txt")" "${p#"$P0 | "}"
  i=$((i + 1))
done
echo
echo "5) 退出码"
show 'grep -q NaN train.log; echo $?'
show 'grep -q ERROR train.log; echo $?'
show 'grep -q ERROR no_such.log; echo $?'
show 'false | true; echo $?'
show 'false | true; echo "${PIPESTATUS[@]}"'
show 'set -o pipefail; false | true; echo $?; set +o pipefail'
show 'grep -q ERROR train.log && echo 有错误 || echo 没有错误'
show 'mkdir -p ckpt && cp train.log ckpt/ && echo 备份完成'
show 'cp no_such.log ckpt/ && echo 备份完成; echo $?'
echo
echo "6) 文件与权限"
show "stat -c '%A %n' a.txt"
show "chmod 600 a.txt; stat -c '%A %n' a.txt"
show "printf '#!/bin/bash\necho hi\n' > run.sh; stat -c '%A %n' run.sh"
show './run.sh'
show 'python "$HERE/perms.py"'

if [ -n "$JSON_OUT" ]; then
  python - "$JSON_OUT" <<'PY'
import json, sys
st = [open(f"stage{i}.txt", encoding="utf-8").read().splitlines() for i in range(5)]
json.dump({"stages": [{"n": len(s), "head": s[:8]} for s in st]}, open(sys.argv[1], "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
PY
fi
