#!/usr/bin/env bash
# 课程 01 第 2 章：SSH 密钥与配置文件。不连接任何服务器：
# 只在一个临时目录里生成一对密钥，再让 ssh 解析一个配置文件，看它最终会怎样连接。
# 运行：bash ssh_keys.sh
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
cd "$WORK" || exit 1
show() { printf '$ %s\n' "$1"; eval "$1"; }

echo "1) 生成一对密钥"
show 'ssh -V 2>&1'
show 'ssh-keygen -q -t ed25519 -N "" -C "student@laptop" -f id_ed25519'
show "stat -c '%A %5s %n' id_ed25519*"
show "tr ' ' '\\n' < id_ed25519.pub"
show 'ssh-keygen -lf id_ed25519.pub'
show 'head -1 id_ed25519'
echo
echo "2) 配置文件：给服务器起一个短名字"
cat > config <<'CFG'
Host gpu
    HostName 10.0.0.42
    User student
    Port 2222
    IdentityFile ~/.ssh/id_ed25519
    LocalForward 8888 localhost:8888
CFG
show 'cat config'
show "ssh -T -F config -G gpu | grep -wE 'hostname|user|port|identityfile|localforward'"
