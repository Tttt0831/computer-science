"""从零写一个迷你 Git：只用标准库，分五步加功能。它写出的 .git 目录，真正的 git 也能读。
  第 1 步 对象库    hash_object / read_object
  第 2 步 树        write_tree：把一个目录存成树对象
  第 3 步 提交      commit_tree：树 + 父提交 + 作者 + 说明
  第 4 步 引用      HEAD 和分支：resolve / update_ref / commit
  第 5 步 历史与检出 log / checkout
用法：
  python mini_git.py init
  python mini_git.py hash-object 文件
  python mini_git.py cat-file 哈希
  python mini_git.py write-tree
  python mini_git.py commit 说明 [时间戳]
  python mini_git.py log
  python mini_git.py branch 名字
  python mini_git.py checkout 提交哈希"""
import hashlib
import sys
import zlib
from pathlib import Path

GIT = Path(".git")
AUTHOR = "Student <student@example.com>"


# ---------- 第 1 步：对象库 ----------
def hash_object(data, kind="blob", write=True):
    """对象 = 类型 + 空格 + 长度 + \\0 + 内容。它的名字是这串字节的 SHA-1，
    存在 .git/objects/前两位/后 38 位，用 zlib 压缩。"""
    raw = f"{kind} {len(data)}".encode() + b"\0" + data
    sha = hashlib.sha1(raw).hexdigest()
    path = GIT / "objects" / sha[:2] / sha[2:]
    if write and not path.exists():                 # 同样的内容只存一份
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(zlib.compress(raw))
    return sha


def read_object(sha):
    raw = zlib.decompress((GIT / "objects" / sha[:2] / sha[2:]).read_bytes())
    head, data = raw.split(b"\0", 1)
    kind, size = head.decode().split()
    assert int(size) == len(data), "对象损坏"
    return kind, data


# ---------- 第 2 步：树 ----------
def write_tree(directory="."):
    """每一项是 “模式 名字\\0” 加 20 字节的哈希；子目录递归存成子树。"""
    entries = []
    for p in Path(directory).iterdir():
        if p.name == ".git":
            continue
        if p.is_dir():
            mode, sha = "40000", write_tree(p)
        else:
            mode, sha = "100644", hash_object(p.read_bytes())
        entries.append((p.name + "/" * p.is_dir(), mode, p.name, sha))
    entries.sort()                    # git 的排序：目录名当作末尾多一个 /
    data = b"".join(f"{mode} {name}".encode() + b"\0" + bytes.fromhex(sha)
                    for _, mode, name, sha in entries)
    return hash_object(data, "tree")


# ---------- 第 3 步：提交 ----------
def commit_tree(tree, parent, message, when):
    lines = [f"tree {tree}"] + ([f"parent {parent}"] if parent else []) + [
        f"author {AUTHOR} {when} +0800",
        f"committer {AUTHOR} {when} +0800", "", message]
    return hash_object(("\n".join(lines) + "\n").encode(), "commit")


# ---------- 第 4 步：引用 ----------
def head_ref():
    """HEAD 文件里写着 “ref: refs/heads/main”：当前在哪个分支上。"""
    return (GIT / "HEAD").read_text().split(": ")[1].strip()


def resolve(name="HEAD"):
    """名字 → 提交哈希。分支是 .git/refs/heads/ 下只装着一个哈希的文件。"""
    path = GIT / (head_ref() if name == "HEAD" else f"refs/heads/{name}")
    return path.read_text().strip() if path.exists() else None


def update_ref(sha, ref=None):
    path = GIT / (ref or head_ref())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(sha + "\n", newline="\n")


def commit(message, when):
    sha = commit_tree(write_tree(), resolve(), message, when)
    update_ref(sha)                                 # 分支向前移一步，指向新提交
    return sha


# ---------- 第 5 步：历史与检出 ----------
def log():
    sha = resolve()
    while sha:                                      # 顺着 parent 一路往回走
        _, data = read_object(sha)
        head, message = data.decode().split("\n\n", 1)
        fields = dict(line.split(" ", 1) for line in head.split("\n"))
        print(sha[:7], message.strip())
        sha = fields.get("parent")


def checkout(sha, directory="."):
    """把一个提交里的文件写回工作目录（只覆盖和新建，不删除多出来的文件）。"""
    _, data = read_object(sha)
    restore(data.decode().split("\n")[0].split()[1], Path(directory))


def restore(tree, directory):
    _, data = read_object(tree)
    i = 0
    while i < len(data):
        sp, nul = data.index(b" ", i), data.index(b"\0", i)
        mode, name, sha = data[i:sp].decode(), data[sp + 1:nul].decode(), data[nul + 1:nul + 21].hex()
        i = nul + 21
        if mode == "40000":
            (directory / name).mkdir(exist_ok=True)
            restore(sha, directory / name)
        else:
            (directory / name).write_bytes(read_object(sha)[1])


def init():
    for sub in ("objects", "refs/heads"):
        (GIT / sub).mkdir(parents=True, exist_ok=True)
    (GIT / "HEAD").write_text("ref: refs/heads/main\n", newline="\n")


def main(args):
    cmd = args[0]
    if cmd == "init":
        init()
    elif cmd == "hash-object":
        print(hash_object(Path(args[1]).read_bytes()))
    elif cmd == "cat-file":
        kind, data = read_object(args[1])
        print(kind, len(data), "字节")
        if kind == "tree":
            i = 0
            while i < len(data):
                nul = data.index(b"\0", i)
                print(" ", data[i:nul].decode(), data[nul + 1:nul + 21].hex())
                i = nul + 21
        else:
            print(data.decode(errors="replace"), end="")
    elif cmd == "write-tree":
        print(write_tree())
    elif cmd == "commit":
        print(commit(args[1], int(args[2]) if len(args) > 2 else 1767578400))
    elif cmd == "log":
        log()
    elif cmd == "branch":
        update_ref(resolve(), f"refs/heads/{args[1]}")
    elif cmd == "checkout":
        checkout(args[1])


if __name__ == "__main__":
    main(sys.argv[1:])
