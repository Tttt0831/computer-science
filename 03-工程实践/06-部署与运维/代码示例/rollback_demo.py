"""第 2 章第 6 节：回滚。
1) 每个版本放在自己的目录里，current 文件写着正在用哪个版本
2) 切换 current：直接覆盖写，和先写临时文件再 os.replace 比较；
   另一个线程一直在读，记下它读到空内容或残缺内容的次数
3) 回滚有多快：改一下指针，和从制品包重新解压、校验比较
4) 只保留最近几个版本：清理旧版本，但正在用的和上一个绝不删
所有文件都在临时目录里真实地读写。"""
import hashlib
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import zipfile
from pathlib import Path

MODEL_MB = 40


def make_release(root, name, seed):
    """一个版本：一份模型文件（MODEL_MB MB）加一份清单。"""
    d = root / "releases" / name
    d.mkdir(parents=True)
    blob = hashlib.sha256(str(seed).encode()).digest() * (MODEL_MB * 2 ** 20 // 32)
    (d / "model.bin").write_bytes(blob)
    meta = {"version": name, "sha256": hashlib.sha256(blob).hexdigest()}
    (d / "manifest.json").write_text(json.dumps(meta), encoding="utf-8")
    return d


def write_naive(path, text):
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def write_atomic(path, text):
    """先写到旁边的临时文件、刷到磁盘，再一步替换过去。返回因被占用而重试的次数。"""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    retries = 0
    while True:
        try:
            os.replace(tmp, path)
            return retries
        except PermissionError:       # Windows：读的人正开着这个文件
            retries += 1


def race(path, writer, names, n_writes=3000):
    """一个线程不停地读 current，另一个线程切换 n_writes 次。"""
    write_atomic(path, names[0])
    stop, stats = threading.Event(), {"reads": 0, "bad": 0, "missing": 0}

    def reader():
        while not stop.is_set():
            try:
                with open(path, encoding="utf-8") as f:
                    s = f.read()
            except (FileNotFoundError, PermissionError):
                stats["missing"] += 1
                continue
            stats["reads"] += 1
            if s not in names:
                stats["bad"] += 1

    t = threading.Thread(target=reader)
    t.start()
    retries, t0 = 0, time.perf_counter()
    for i in range(n_writes):
        r = writer(path, names[i % 2])
        retries += r or 0
    dt = time.perf_counter() - t0
    stop.set()
    t.join()
    return dict(stats, retries=retries, sec=round(dt, 2))


def verify(d):
    meta = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    h = hashlib.sha256((d / "model.bin").read_bytes()).hexdigest()
    return h == meta["sha256"]


def main():
    out = {}
    root = Path(tempfile.mkdtemp())
    names = ["v1", "v2"]
    for i, name in enumerate(names + ["v3"]):
        make_release(root, name, i)
    cur = root / "current"
    write_atomic(cur, "v2")

    print("1) 目录结构（每个版本一个目录，current 指向正在用的那个）")
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root).as_posix()
        n = p.stat().st_size if p.is_file() else 0
        size = f"{n / 2 ** 20:6.1f} MB" if n > 2 ** 20 else f"{n:6d} B" if n else ""
        if p.name == "current":
            size = f"内容是 {cur.read_text(encoding='utf-8')}"
        print(f"   {rel:<28}{size}".rstrip())

    print("\n2) 切换 current 3000 次，另一个线程同时一直在读")
    ways = [("直接覆盖写", write_naive), ("临时文件 + os.replace", write_atomic)]
    for label, fn in ways:
        r = race(cur, fn, names)
        out[label] = r
        bad = r["bad"] / r["reads"]
        print(f"   {label}（切换 3000 次用了 {r['sec']} 秒）")
        print(f"      读了 {r['reads']:,} 次，读到空的或残缺的 {r['bad']:,} 次"
              f"（{bad:.2%}），打不开 {r['missing']:,} 次")
        if r["retries"]:
            print(f"      替换时文件正被读、要重试 {r['retries']:,} 次")

    print("\n3) 回滚到 v1 要多久")
    write_atomic(cur, "v2")
    t0 = time.perf_counter()
    write_atomic(cur, "v1")
    t_ptr = time.perf_counter() - t0
    ok = verify(root / "releases" / cur.read_text(encoding="utf-8"))
    print(f"   改指针：{t_ptr * 1e3:.2f} 毫秒（v1 的目录还在，校验 {ok}）")

    pkg = root / "v1.zip"                   # 如果 v1 已经删了，只能从制品包恢复
    with zipfile.ZipFile(pkg, "w", zipfile.ZIP_DEFLATED) as z:
        for p in (root / "releases" / "v1").iterdir():
            z.write(p, p.name)
    shutil.rmtree(root / "releases" / "v1")
    t0 = time.perf_counter()
    with zipfile.ZipFile(pkg) as z:
        z.extractall(root / "releases" / "v1")
    t_unzip = time.perf_counter() - t0
    ok = verify(root / "releases" / "v1")
    t_all = time.perf_counter() - t0
    print(f"   从制品包恢复：解压 {t_unzip:.2f} 秒，加上校验共 {t_all:.2f} 秒"
          f"（{MODEL_MB} MB，校验 {ok}）")
    print(f"   相差 {t_all / t_ptr:,.0f} 倍；模型越大差得越多，"
          "真实的服务还要重启进程、预热、通过就绪检查")
    out["rollback"] = {"pointer_ms": round(t_ptr * 1e3, 3),
                       "unzip_s": round(t_unzip, 3), "restore_s": round(t_all, 3)}

    print("\n4) 只保留最近 3 个版本")
    write_atomic(cur, "v3")
    for i, name in enumerate(["v4", "v5"]):
        make_release(root, name, 10 + i)
        prev = cur.read_text(encoding="utf-8")
        write_atomic(cur, name)
        rel = sorted((root / "releases").iterdir(), key=lambda p: int(p.name[1:]))
        keep = {cur.read_text(encoding="utf-8"), prev}
        keep |= {p.name for p in rel[-3:]}
        gone = [p.name for p in rel if p.name not in keep]
        for g in gone:
            shutil.rmtree(root / "releases" / g)
        left = sorted(p.name for p in (root / "releases").iterdir())
        print(f"   发布 {name}：删掉 {gone or '无'}，剩下 {left}，可回滚到 {prev}")
        out.setdefault("keep", []).append(
            {"release": name, "gone": gone, "left": left})
    shutil.rmtree(root)
    if len(sys.argv) > 1:
        json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False)


if __name__ == "__main__":
    main()
