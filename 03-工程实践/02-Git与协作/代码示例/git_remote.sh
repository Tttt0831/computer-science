#!/usr/bin/env bash
# 课程 02 第 3 章：远程仓库。两个人（alice、bob）克隆同一个仓库，各自提交、推送、拉取。
# 运行：bash git_remote.sh [前缀]   三个仓库的提交图存成 前缀-origin.json 等三个文件
# “远程仓库”用本机上的一个裸仓库代替，不联网。在临时目录里做，结束时自动删掉；
# 作者和时间是固定的，不读你自己的 git 配置。
set -euo pipefail
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 PYTHONUTF8=1
HERE=$(cd "$(dirname "$0")" && pwd)
PREFIX=${1:+$(cd "$(dirname "$1")" && pwd)/$(basename "$1")}
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
cd "$WORK"
WIN=$(pwd -W 2>/dev/null || pwd)
# 输出里的临时目录换成 <实验目录>；进度信息用回车符覆盖同一行，只留最后一条
show() { printf '$ %s\n' "$1"; { eval "$1" 2>&1 || echo "（退出码 $?）"; } \
  | sed -e "s#$WIN#<实验目录>#g" -e "s#$WORK#<实验目录>#g" -e "s/.*\r//"; }
T=1767578400
as() {  # as 名字：之后的提交都记在这个人名下，时间往后推一小时
  T=$((T + 3600))
  export GIT_AUTHOR_NAME=$1 GIT_AUTHOR_EMAIL=$1@example.com
  export GIT_COMMITTER_NAME=$1 GIT_COMMITTER_EMAIL=$1@example.com
  export GIT_AUTHOR_DATE="$T +0800" GIT_COMMITTER_DATE="$T +0800"
}
snap() {
  [ -z "$PREFIX" ] && return
  for r in origin alice bob; do
    (cd "$WORK/$r" && python "$HERE/dag.py" "$PREFIX-$r.json" "$1")
  done
}
[ -z "$PREFIX" ] || rm -f "$PREFIX"-{origin,alice,bob}.json

# 准备：一个裸仓库当作“远程”，先放进一个初始提交
git init -q --bare -b main origin
git init -q -b main seed && cd seed
printf 'lr = 0.01\nepochs = 10\n' > config.py
printf 'from config import *\nprint("train", lr, epochs)\n' > train.py
as Student; git add -A; git commit -q -m '初始版本'
git push -q ../origin main
cd .. && rm -rf seed

echo "1) 两个人各自克隆"
for who in alice bob; do
  git clone -q origin "$who"
  git -C "$who" remote set-url origin ../origin    # 用相对路径，输出里短一些
done
cd alice
show 'git branch -a'
show 'git log --oneline --decorate'
snap '克隆之后'
echo
echo "2) bob 先改完、先推送"
cd ../bob && as bob
sed -i 's#print("train", lr, epochs)#print("train", lr, epochs, flush=True)#' train.py
git commit -q -am '日志立即刷新'
show 'git push'
snap 'bob 推送'
echo
echo "3) alice 不知道 bob 推送过，提交以后再推送"
cd ../alice && as alice
printf 'patience = 3\n' >> config.py
git commit -q -am '加入早停的耐心值'
snap 'alice 提交'
show 'git push'
show 'git fetch && git status -sb | head -1'
show 'git log --graph --oneline --all'
snap 'alice 取回'
as alice
show 'git pull --rebase'
show 'git log --graph --oneline --all'
snap 'alice 变基'
show 'git push'
snap 'alice 推送'
echo
echo "4) bob 拉取，三边又一样了"
cd ../bob
show 'git pull'
show 'git log --oneline'
snap 'bob 拉取'
echo
echo "5) 在自己的分支上开发，推送后发起合并请求"
cd ../alice && as alice
git switch -q -c eval-script
printf 'print("eval")\n' > eval.py
git add eval.py && git commit -q -m '加入评测脚本'
show 'git push -u origin eval-script'
show 'git branch -vv'
snap 'alice 推送分支'
