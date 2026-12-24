#!/usr/bin/env bash
# 课程 01 第 3 章：幂等，重跑不出错。
# 在 Git Bash（Windows）或 Linux 的 bash 里运行：bash idempotent_demo.sh
# 三种写法各跑几次：第一次在第 3 步失败（模拟网络中断），然后重跑。实验在临时目录里做。

HERE=$(cd "$(dirname "$0")" && pwd)
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
cp "$HERE/prepare_naive.sh" "$HERE/prepare.sh" "$WORK/"

fresh() {   # 建一个新的工作目录：远端有 3 个数据文件，并且安排第一次运行失败
  rm -rf "$WORK/$1"; mkdir -p "$WORK/$1/remote"; cd "$WORK/$1" || exit 1
  for x in a b c; do echo "id,value" > "remote/$x.csv"; done
  touch FAIL_ONCE
}
run() {     # run 第几次 命令：运行一次，报告退出码
  echo "第 $1 次运行"
  eval "$2" 2>&1
  echo "  （退出码 $?）"
}

echo "1) 朴素写法：mkdir 和 >>"
fresh naive
run 1 "bash ../prepare_naive.sh"
run 2 "bash ../prepare_naive.sh"
echo
echo "2) 只把 mkdir 换成 mkdir -p"
fresh naive_p
run 1 "MKDIR='mkdir -p' bash ../prepare_naive.sh"
run 2 "MKDIR='mkdir -p' bash ../prepare_naive.sh"
echo "\$ cat index.txt"
cat index.txt
echo
echo "3) 幂等写法：每一步可以重做，做完打标记"
fresh good
run 1 "bash ../prepare.sh"
echo "\$ ls .done"
ls .done
run 2 "bash ../prepare.sh"
run 3 "bash ../prepare.sh"
echo "\$ cat index.txt"
cat index.txt
