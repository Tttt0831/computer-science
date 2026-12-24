#!/usr/bin/env bash
# 课程 02 第 3 章：一个待评审的合并请求。生成它的差异，练习代码评审。
# 运行：bash review_demo.sh [差异另存为.json]
# 在临时目录里做实验，结束时自动删掉。作者和时间是固定的；不读你自己的 git 配置。
# 注意：这个合并请求里故意埋了几个问题，代码里的“密钥”是随手编的。
set -euo pipefail
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 PYTHONUTF8=1
export GIT_AUTHOR_NAME=alice GIT_AUTHOR_EMAIL=alice@example.com
export GIT_COMMITTER_NAME=alice GIT_COMMITTER_EMAIL=alice@example.com
export GIT_AUTHOR_DATE="1767578400 +0800" GIT_COMMITTER_DATE="1767578400 +0800"
JSON_OUT=${1:+$(cd "$(dirname "$1")" && pwd)/$(basename "$1")}
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
cd "$WORK"
show() { printf '$ %s\n' "$1"; eval "$1" 2>&1 || echo "（退出码 $?）"; }

git init -q -b main proj && cd proj
cat > metrics.py <<'PY'
def accuracy(pred, label):
    correct = sum(p == l for p, l in zip(pred, label))
    return correct / len(label)
PY
cat > eval.py <<'PY'
import csv

from metrics import accuracy


def load(path):
    with open(path) as f:
        rows = list(csv.reader(f))
    return [int(r[0]) for r in rows], [int(r[1]) for r in rows]


pred, label = load("data/val.csv")
print("accuracy", accuracy(pred, label))
PY
git add -A && git commit -q -m '评测脚本'

git switch -q -c add-f1
cat >> metrics.py <<'PY'


def f1_score(pred, label):
    tp = sum(p == 1 and l == 1 for p, l in zip(pred, label))
    fp = sum(p == 1 and l == 0 for p, l in zip(pred, label))
    fn = sum(p == 0 and l == 1 for p, l in zip(pred, label))
    precision = tp / (tp + fp)
    recall = tp / (tp + fp)
    return 2 * precision * recall / (precision + recall)
PY
python - <<'PY'
s = open("eval.py", encoding="utf-8").read()
s = s.replace("import csv\n", "import csv\nimport os\n")
s = s.replace("from metrics import accuracy", "from metrics import accuracy, f1_score")
s = s.replace('load("data/val.csv")', 'load("D:/alice/projects/data/val.csv")')
s += 'print("f1", f1_score(pred, label))\n'
s += 'os.environ["WANDB_API_KEY"] = "8f3a9c0e5b2d4f6a"  # 调试用\n'
open("eval.py", "w", encoding="utf-8", newline="\n").write(s)
PY
GIT_AUTHOR_DATE="1767582000 +0800" GIT_COMMITTER_DATE="1767582000 +0800" \
  git commit -q -am '加入 F1 指标'

echo "1) 合并请求里改了什么"
show 'git log --oneline main..add-f1'
show 'git diff --stat main...add-f1'
show 'git diff main...add-f1'
if [ -n "$JSON_OUT" ]; then
  git diff main...add-f1 | python -c '
import json, sys
json.dump({"diff": sys.stdin.read()}, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False)
' "$JSON_OUT"
fi
