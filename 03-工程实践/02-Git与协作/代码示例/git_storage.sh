#!/usr/bin/env bash
# 课程 02 第 1 章：保存 10 个版本，复制整个目录和用 git 各占多少空间。
# 运行：bash git_storage.sh [数据另存为.json]
# 用课程 01 的代码示例目录当作“项目”，每个版本只改其中一个文件。实验在临时目录里做。
set -euo pipefail
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 PYTHONUTF8=1
export GIT_AUTHOR_NAME=Student GIT_AUTHOR_EMAIL=student@example.com
export GIT_COMMITTER_NAME=Student GIT_COMMITTER_EMAIL=student@example.com
export GIT_AUTHOR_DATE="1767578400 +0800" GIT_COMMITTER_DATE="1767578400 +0800"
HERE=$(cd "$(dirname "$0")" && pwd)
JSON_OUT=${1:+$(cd "$(dirname "$1")" && pwd)/$(basename "$1")}
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
cp -r "$HERE/../../01-命令行与Linux/代码示例" "$WORK/proj"
cd "$WORK/proj"
kb() { du -sb "$@" | awk '{s += $1} END {printf "%.1f", s / 1024}'; }
FILES=(*)
N=10

echo "1) 项目：$(ls | wc -l) 个文件，共 $(kb .) KB"
git init -q -b main
git add -A && git commit -q -m "版本 1"
mkdir ../copies && cp -r . ../copies/v1 && rm -rf ../copies/v1/.git
echo "版本 1 copies=$(kb ../copies) git=$(kb .git/objects)" > ../sizes.txt
for v in $(seq 2 $N); do
  f=${FILES[$(( (v * 7) % ${#FILES[@]} ))]}          # 每个版本改一个文件
  echo "# 版本 $v 改了这一行" >> "$f"
  git commit -q -am "版本 $v：改 $f"
  cp -r . "../copies/v$v" && rm -rf "../copies/v$v/.git"
  echo "版本 $v copies=$(kb ../copies) git=$(kb .git/objects)" >> ../sizes.txt
done
echo
echo "2) 保存 $N 个版本"
echo "每个版本复制一份整个目录：$(kb ../copies) KB"
echo "git 的对象（每个对象单独压缩）：$(kb .git/objects) KB，$(git count-objects | cut -d, -f1)"
git gc -q
echo "git gc 打包以后（相似的对象之间只存差异）：$(kb .git/objects) KB"
echo
echo "3) 每个版本都还在，而且知道改了什么"
printf '$ %s\n' 'git log --oneline | head -4'
git log --oneline | head -4
printf '$ %s\n' 'git diff --stat HEAD~3 HEAD'
git diff --stat HEAD~3 HEAD
if [ -n "$JSON_OUT" ]; then
  python - ../sizes.txt "$JSON_OUT" "$(kb .git/objects)" <<'EOF'
import json, re, sys
rows = [dict(v=int(m[0]), copies=float(m[1]), git=float(m[2]))
        for m in re.findall(r"版本 (\d+) copies=([\d.]+) git=([\d.]+)", open(sys.argv[1], encoding="utf-8").read())]
json.dump({"rows": rows, "packed": float(sys.argv[3])}, open(sys.argv[2], "w", encoding="utf-8"))
EOF
fi
