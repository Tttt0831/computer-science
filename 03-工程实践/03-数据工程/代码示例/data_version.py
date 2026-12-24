"""从零写一个很小的数据版本工具：文件按内容的哈希存放，一个版本就是一份清单。
思路和 DVC、git-lfs 一样：大文件不进 git，进 git 的只是几百字节的清单。
"""
import hashlib
import json
import os
import shutil


def file_hash(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def snapshot(root):
    """目录 → 清单 {相对路径: {"sha256", "size"}}。
    遍历时排序，结果和文件系统列出文件的顺序无关。"""
    files = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for name in sorted(filenames):
            p = os.path.join(dirpath, name)
            rel = os.path.relpath(p, root).replace(os.sep, "/")
            files[rel] = {"sha256": file_hash(p), "size": os.path.getsize(p)}
    return files


def version_id(files):
    """清单本身的哈希就是版本号：任何一个文件变了，版本号就变。"""
    text = json.dumps(files, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def diff(old, new):
    added = sorted(set(new) - set(old))
    removed = sorted(set(old) - set(new))
    changed = sorted(p for p in set(old) & set(new)
                     if old[p]["sha256"] != new[p]["sha256"])
    return added, removed, changed


class Store:
    """内容寻址的存储：文件放在 objects/前两位/其余位，内容相同只存一份。"""

    def __init__(self, path):
        self.path = path

    def obj(self, h):
        return os.path.join(self.path, "objects", h[:2], h[2:])

    def commit(self, root, message):
        files = snapshot(root)
        new = 0
        for rel, info in files.items():
            dst = self.obj(info["sha256"])
            if not os.path.exists(dst):
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copyfile(os.path.join(root, rel), dst)
                new += 1
        vid = version_id(files)
        os.makedirs(os.path.join(self.path, "versions"), exist_ok=True)
        with open(os.path.join(self.path, "versions", vid + ".json"), "w",
                  encoding="utf-8") as f:
            json.dump({"message": message, "files": files}, f,
                      ensure_ascii=False, indent=1, sort_keys=True)
        return vid, new

    def load(self, vid):
        path = os.path.join(self.path, "versions", vid + ".json")
        with open(path, encoding="utf-8") as f:
            return json.load(f)

    def checkout(self, vid, root):
        """把目录恢复成某个版本：多的删掉，缺的和不一样的从存储里取回。"""
        want = self.load(vid)["files"]
        have = snapshot(root)
        for rel in set(have) - set(want):
            os.remove(os.path.join(root, rel))
        fetched = 0
        for rel, info in want.items():
            if have.get(rel, {}).get("sha256") != info["sha256"]:
                dst = os.path.join(root, rel)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copyfile(self.obj(info["sha256"]), dst)
                fetched += 1
        return fetched
