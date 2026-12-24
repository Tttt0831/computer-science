#!/usr/bin/env bash
# 课程 02 第 3 章：同一份代码，三套测试。看它们各自的覆盖率和变异得分。
# 运行：bash testing_demo.sh [结果目录]   给了目录就把每套测试的详细结果存成 JSON
set -euo pipefail
export PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
cd "$(dirname "$0")"
OUT=${1:-}
show() { printf '$ %s\n' "$1"; eval "$1" 2>&1 || echo "（退出码 $?）"; }
SUITES="test_batching_v1 test_batching_lazy test_batching_v2"

echo "1) 三套测试都能通过"
for t in $SUITES; do show "python -m unittest $t 2>&1 | tail -1"; done
echo
echo "2) 行覆盖率"
for t in $SUITES; do
  show "python minicov.py batching.py $t.py"
  [ -z "$OUT" ] || python minicov.py batching.py $t.py "$OUT/cov-$t.json" > /dev/null
done
echo
echo "3) 变异测试"
show "python mutate.py batching.py test_batching_v1.py"
for t in test_batching_lazy test_batching_v2; do
  show "python mutate.py batching.py $t.py | tail -1"
done
if [ -n "$OUT" ]; then
  for t in $SUITES; do python mutate.py batching.py $t.py "$OUT/mut-$t.json" > /dev/null; done
fi
