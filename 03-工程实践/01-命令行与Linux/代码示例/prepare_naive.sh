#!/usr/bin/env bash
# 数据准备的朴素写法：第一次运行没问题，失败后重跑就出事。对照 prepare.sh。
# 在一个有 remote/ 目录（里面是几个 .csv）的目录里运行：bash prepare_naive.sh
# 如果当前目录里有 FAIL_ONCE 文件，第 3 步会在写第 3 个文件时失败一次（模拟网络中断）。
set -euo pipefail
MKDIR=${MKDIR:-mkdir}      # 演示用：MKDIR="mkdir -p" 时只修好第一个问题

echo "  1 下载";   $MKDIR downloads; cp remote/*.csv downloads/
echo "  2 解压";   $MKDIR data;      cp downloads/*.csv data/
echo "  3 建索引"
n=0
for f in data/*.csv; do
  n=$((n + 1))
  if [ "$n" = 3 ] && [ -f FAIL_ONCE ]; then
    rm FAIL_ONCE; echo "  网络中断，退出" >&2; exit 1
  fi
  echo "$f" >> index.txt                     # 追加：重跑一次就多一份
done
echo "  4 统计：索引里有 $(wc -l < index.txt) 个文件"
