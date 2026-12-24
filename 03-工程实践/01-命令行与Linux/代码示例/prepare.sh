#!/usr/bin/env bash
# 数据准备的幂等写法：失败后重跑，从断掉的那一步接着做；全部做完后再跑，什么也不改变。
# 在一个有 remote/ 目录（里面是几个 .csv）的目录里运行：bash prepare.sh
# 如果当前目录里有 FAIL_ONCE 文件，第 3 步会在写第 3 个文件时失败一次（模拟网络中断）。
# 想全部重做：rm -rf .done
set -euo pipefail

step() {   # step 名字 函数：做过就跳过；成功做完才打上标记
  if [ -f ".done/$1" ]; then echo "  $1：已完成，跳过"; return 0; fi
  echo "  $1"
  "$2"
  touch ".done/$1"
}

download() { mkdir -p downloads; cp remote/*.csv downloads/; }
unpack()   { mkdir -p data; cp downloads/*.csv data/; }
build_index() {
  local n=0
  : > index.tmp                              # 每次从空文件开始，写完再换上去
  for f in data/*.csv; do
    n=$((n + 1))
    if [ "$n" = 3 ] && [ -f FAIL_ONCE ]; then
      rm FAIL_ONCE; echo "  网络中断，退出" >&2; exit 1
    fi
    echo "$f" >> index.tmp
  done
  mv index.tmp index.txt
}
stats() { echo "  索引里有 $(wc -l < index.txt) 个文件"; }

mkdir -p .done
step "1 下载" download
step "2 解压" unpack
step "3 建索引" build_index
step "4 统计" stats
