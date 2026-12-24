"""第 1 章：从零写的容器镜像构建器（极简版）。

镜像是一叠层。每层是一个 tar 包，只记录相对下面各层新增或修改的文件；
删除的文件记成一个空的“白化”条目 .wh.文件名。层按内容的 sha256 命名，
相同的层只存一份。构建文件每行一条指令：
  COPY 源 目标     从构建目录复制文件或目录
  RUN 步骤名       调用 STEPS 里注册的一个 Python 函数，在根目录里改文件
  ENV 键=值        只改元数据，不产生层
  CMD 文件         容器启动时运行的 Python 文件
缓存：每条指令的缓存键 = sha256(上一条的键 + 指令文本 + COPY 的源文件内容)，
键相同就直接用上次产生的层，不再执行。

和真正的容器的差别：真正的镜像里有完整的操作系统文件和 Python 解释器，
运行时用内核的命名空间和 cgroup 把进程隔离起来；这里只打包了 Python 包和
应用代码，解释器借用本机的，隔离只靠 python -I -S（不读 PYTHON 开头的
环境变量，不加载本机的 site-packages）。"""
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

STEPS = {}


def step(fn):
    STEPS[fn.__name__] = fn
    return fn


def snapshot(root):
    """根目录下每个文件的 (相对路径 → 内容哈希)。"""
    out = {}
    for p in sorted(Path(root).rglob("*")):
        if p.is_file():
            out[p.relative_to(root).as_posix()] = hashlib.sha256(
                p.read_bytes()).hexdigest()
    return out


def make_layer(root, before, after):
    """比较前后两个快照，把变化打成 tar：时间、属主都固定，条目按路径排序，
    所以同样的变化总是得到同样的字节、同样的哈希。"""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.PAX_FORMAT) as tar:
        names = sorted(set(before) | set(after))
        for name in names:
            if name in after and before.get(name) != after[name]:
                data = (Path(root) / name).read_bytes()
                info = tarfile.TarInfo(name)
                info.size, info.mtime, info.mode = len(data), 0, 0o644
                tar.addfile(info, io.BytesIO(data))
            elif name not in after:                       # 删掉了：白化条目
                d, _, base = name.rpartition("/")
                info = tarfile.TarInfo((d + "/" if d else "") + ".wh." + base)
                info.mtime = 0
                tar.addfile(info, io.BytesIO(b""))
    data = buf.getvalue()
    return hashlib.sha256(data).hexdigest(), data


def apply_layer(root, data):
    """把一层叠到根目录上：普通条目写文件，白化条目删文件。"""
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        for m in tar.getmembers():
            d, _, base = m.name.rpartition("/")
            if base.startswith(".wh."):
                (Path(root) / d / base[4:]).unlink(missing_ok=True)
            else:
                p = Path(root) / m.name
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(tar.extractfile(m).read())


class Store:
    """层的仓库：layers/<哈希>.tar，加一个缓存表 cache.json。"""

    def __init__(self, path):
        self.path = Path(path)
        (self.path / "layers").mkdir(parents=True, exist_ok=True)
        self.cache_file = self.path / "cache.json"
        self.cache = (json.loads(self.cache_file.read_text())
                      if self.cache_file.exists() else {})

    def put(self, digest, data):
        p = self.path / "layers" / f"{digest}.tar"
        if not p.exists():
            p.write_bytes(data)

    def get(self, digest):
        return (self.path / "layers" / f"{digest}.tar").read_bytes()

    def size(self):
        return sum(p.stat().st_size for p in (self.path / "layers").iterdir())

    def save(self):
        self.cache_file.write_text(json.dumps(self.cache))


def input_hash(ctx, src):
    """COPY 的源文件内容的哈希：源文件变了，缓存键就变。"""
    h = hashlib.sha256()
    p = Path(ctx) / src
    files = sorted(p.rglob("*")) if p.is_dir() else [p]
    for f in files:
        if f.is_file():
            h.update(f.relative_to(ctx).as_posix().encode())
            h.update(f.read_bytes())
    return h.hexdigest()


def copy_layer(ctx, src, dst):
    """COPY 产生的层就是被复制的那些文件，不需要看下面的层里有什么。
    目标以 / 结尾时，复制到这个目录里面。"""
    stage = Path(tempfile.mkdtemp())
    try:
        s, d = Path(ctx) / src, stage / dst.lstrip("/")
        if dst.endswith("/") and s.is_file():
            d = d / s.name
        if s.is_dir():
            shutil.copytree(s, d)
        else:
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(s, d)
        return make_layer(stage, {}, snapshot(stage))
    finally:
        shutil.rmtree(stage)


def build(buildfile, ctx, store):
    """按构建文件逐条执行。返回 (镜像, 每条指令的记录)。
    命中缓存的层先不解开；只有要执行 RUN 时，才把还没解开的层叠到根目录上。"""
    root = Path(tempfile.mkdtemp())
    key, layers, pending, env, cmd, log = "", [], [], {}, None, []
    try:
        for line in buildfile.strip().splitlines():
            op, _, arg = line.strip().partition(" ")
            if op in ("ENV", "CMD"):
                if op == "ENV":
                    k, _, v = arg.partition("=")
                    env[k] = v
                else:
                    cmd = arg
                log.append({"line": line, "kind": "元数据"})
                continue
            extra = input_hash(ctx, arg.split()[0]) if op == "COPY" else ""
            key = hashlib.sha256((key + line + extra).encode()).hexdigest()
            t0 = time.perf_counter()
            if key in store.cache:                           # 命中缓存
                digest, kind = store.cache[key], "缓存"
                pending.append(digest)
            elif op == "COPY":
                digest, data = copy_layer(ctx, *arg.split())
                store.put(digest, data)
                kind = "执行"
                pending.append(digest)
            else:                                            # RUN
                for d in pending:                            # 先把下面的层解开
                    apply_layer(root, store.get(d))
                pending = []
                before = snapshot(root)
                STEPS[arg](root)
                digest, data = make_layer(root, before, snapshot(root))
                store.put(digest, data)
                kind = "执行"
            store.cache[key] = digest
            layers.append(digest)
            log.append({"line": line, "kind": kind, "digest": digest,
                        "size": len(store.get(digest)),
                        "secs": time.perf_counter() - t0})
        store.save()
    finally:
        shutil.rmtree(root)
    manifest = {"layers": layers, "env": env, "cmd": cmd}
    image_id = hashlib.sha256(json.dumps(manifest, sort_keys=True)
                              .encode()).hexdigest()
    return {"id": image_id, **manifest}, log


def run(image, store, timeout=60):
    """把各层依次解到一个新的根目录，用隔离模式的 Python 运行 CMD。"""
    root = Path(tempfile.mkdtemp())
    try:
        for d in image["layers"]:
            apply_layer(root, store.get(d))
        env = {"SYSTEMROOT": os.environ.get("SYSTEMROOT", ""), **image["env"]}
        p = subprocess.run([sys.executable, "-I", "-S", "-X", "utf8", image["cmd"]],
                           cwd=root / "app", env=env, capture_output=True,
                           text=True, encoding="utf-8", timeout=timeout)
        return p.stdout + p.stderr
    finally:
        shutil.rmtree(root)


# ---- RUN 能调用的步骤 ----
@step
def pip_install(root):
    """按 /app/requirements.txt，把本机已经装好的包的文件复制到 /site。
    （真正的 pip 会从网上下载；这里不联网，复制的文件和下载的一样。）"""
    import importlib.metadata as md
    for name in (root / "app" / "requirements.txt").read_text().split():
        dist = md.distribution(name)
        for f in dist.files:
            if ".." in f.parts or "__pycache__" in f.parts:
                continue
            dst = root / "site" / f.as_posix()
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(dist.locate_file(f), dst)


@step
def fetch_data(root):
    """下载一个 30 MB 的原始数据文件（用固定种子生成的字节代替）。"""
    import random
    (root / "tmp").mkdir(exist_ok=True)
    (root / "tmp" / "raw.bin").write_bytes(random.Random(0).randbytes(30_000_000))


@step
def make_index(root):
    """从原始数据算出一个很小的索引文件。"""
    raw = (root / "tmp" / "raw.bin").read_bytes()
    (root / "app" / "index.txt").write_text(hashlib.sha256(raw).hexdigest())


@step
def clean_tmp(root):
    shutil.rmtree(root / "tmp")


@step
def fetch_index_clean(root):
    """下载、处理、删除放在同一步里：原始数据不会进入任何一层。"""
    fetch_data(root)
    make_index(root)
    clean_tmp(root)
