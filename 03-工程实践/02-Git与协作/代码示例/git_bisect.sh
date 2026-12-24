#!/usr/bin/env bash
# 课程 02 第 2 章：用 git bisect 在 100 个提交里二分查找第一个出错的提交。
# 运行：bash git_bisect.sh [出错的是第几个提交，默认 73] [查找过程另存为.json]
# 在临时目录里做实验，结束时自动删掉。作者和时间是固定的；不读你自己的 git 配置。
set -euo pipefail
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 PYTHONUTF8=1
export GIT_AUTHOR_NAME=Student GIT_AUTHOR_EMAIL=student@example.com
export GIT_COMMITTER_NAME=Student GIT_COMMITTER_EMAIL=student@example.com
BAD=${1:-73}
JSON_OUT=${2:+$(cd "$(dirname "$2")" && pwd)/$(basename "$2")}
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
cd "$WORK"
show() { printf '$ %s\n' "$1"; eval "$1" 2>&1 || echo "（退出码 $?）"; }
T=1767578400

# 检查脚本：放在仓库外面，bisect 切换提交时它不会跟着变
cat > check.py <<'EOF'
import sys
sys.path.insert(0, ".")
from metrics import accuracy
sys.exit(0 if accuracy(3, 4) == 0.75 else 1)     # 退出码 0 = 好，1 = 坏
EOF

git init -q -b main proj && cd proj
for i in $(seq 1 100); do
  T=$((T + 600)); export GIT_AUTHOR_DATE="$T +0800" GIT_COMMITTER_DATE="$T +0800"
  op="/"
  [ "$i" -lt "$BAD" ] || op="//"           # 从第 BAD 个提交起，除法写错了
  printf 'VERSION = %d\n\n\ndef accuracy(correct, total):\n' "$i" > metrics.py
  printf '    return correct %s total\n' "$op" >> metrics.py
  git add metrics.py && git commit -q -m "第 $i 次修改"
done

echo "1) 100 个提交，最新的那个是坏的"
show 'git log --oneline -3'
show 'python ../check.py && echo 好 || echo 坏'
echo
echo "2) 告诉 git 一个坏的、一个好的提交，让它自动二分"
show 'git bisect start HEAD $(git rev-list --max-parents=0 HEAD)'
show 'git bisect run python ../check.py | grep -E "^\[|is the first"'
show 'git bisect log | grep -c "^git bisect \(good\|bad\)"'
if [ -n "$JSON_OUT" ]; then
  git bisect log | python -c '
import json, re, sys
pat = r"^# (good|bad): \[\w+\] 第 (\d+) 次修改"
steps = [{"n": int(m.group(2)), "good": m.group(1) == "good"}
         for m in re.finditer(pat, sys.stdin.read(), re.M)]
json.dump({"total": 100, "bad": '"$BAD"', "steps": steps}, open(sys.argv[1], "w"))
' "$JSON_OUT"
fi
show 'git bisect reset'
