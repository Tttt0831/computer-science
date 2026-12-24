"""原子写入：保存检查点写到一半，进程被杀掉，留下的文件还能用吗？
子进程像训练一样循环“算一会儿、存一次检查点”，父进程在随机时刻把它强行杀掉，
然后检查磁盘上的文件。三种保存方式各试 N 次：
  直接写        open(path, "wb") 然后一块一块写进去
  原子写        先写 path.tmp，再用 os.replace 一步换掉旧文件
  原子写+fsync  同上，换之前先确认数据真的到了磁盘上（防断电）
用法：python atomic_write.py [数据另存为.json]"""
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SIZE = 32 * 2**20          # 每个检查点 32 MiB
CHUNK = 2**20              # 每次写 1 MiB
COMPUTE = 0.05             # 两次保存之间“算” 50 毫秒
N = 40                     # 每种方式试几次
MODES = {"direct": "直接写", "atomic": "原子写", "fsync": "原子写+fsync"}


def make(version, body):
    """文件格式：一行 JSON 头 + 正文 + 结尾标记。长度不对或者结尾不对，就是坏的。"""
    head = json.dumps({"version": version}).encode() + b"\n"
    return head + body + b"\nEND %d" % version


def save_direct(path, data):
    with open(path, "wb") as f:             # 打开的这一刻，旧文件就被清空了
        for i in range(0, len(data), CHUNK):
            f.write(data[i:i + CHUNK])


def replace(tmp, path, tries=100):
    """os.replace 一步换掉旧文件。Windows 上目标文件可能正被杀毒软件扫描、
    暂时打不开，这时等 20 毫秒再试。返回重试了几次。"""
    for i in range(tries):
        try:
            os.replace(tmp, path)
            return i
        except PermissionError:
            if i == tries - 1:
                raise
            time.sleep(0.02)


def save_atomic(path, data, fsync=False):
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        for i in range(0, len(data), CHUNK):
            f.write(data[i:i + CHUNK])
        if fsync:
            f.flush()
            os.fsync(f.fileno())            # 等数据真的写到磁盘上（防断电，很慢）
    return replace(tmp, path)               # 要么还是旧文件，要么是完整的新文件


def check(path):
    """返回 (状态, 版本, 写完的比例)。"""
    if not path.exists():
        return "不存在", None, 0.0
    data = path.read_bytes()
    try:
        v = json.loads(data.split(b"\n", 1)[0])["version"]
        full = len(make(v, b"")) + SIZE
        if len(data) == full and data.endswith(b"\nEND %d" % v):
            return "完整", v, 1.0
        return "损坏", v, len(data) / full
    except (ValueError, KeyError):
        return "损坏", None, len(data) / (SIZE + 20)


def child(mode, path):
    """被父进程启动：不停地算、存。每存完一次报告：版本、重试次数、此刻的时间，
    以及写入、fsync、replace 各用了多少毫秒。"""
    body = random.Random(0).randbytes(SIZE)
    path, v = Path(path), 1
    print("ready", flush=True)
    while True:
        time.sleep(COMPUTE)
        data = make(v, body)
        t0 = time.perf_counter()
        tf, retry = 0.0, 0
        if mode == "direct":
            save_direct(path, data)
        else:                               # 和 save_atomic 一样，只是分段计时
            tmp = path.with_name(path.name + ".tmp")
            with open(tmp, "wb") as f:
                for i in range(0, len(data), CHUNK):
                    f.write(data[i:i + CHUNK])
                if mode == "fsync":
                    t1 = time.perf_counter()
                    f.flush()
                    os.fsync(f.fileno())
                    tf = time.perf_counter() - t1
        t2 = time.perf_counter()
        if mode != "direct":
            retry = replace(tmp, path)
        t3 = time.perf_counter()
        ms = [t3, t2 - t0 - tf, tf, t3 - t2]
        print(v, retry, *(f"{x * 1000:.2f}" for x in ms), flush=True)
        v += 1


def trial(mode, rng, d):
    path = d / "ckpt.bin"
    body = random.Random(0).randbytes(SIZE)
    save_direct(path, make(0, body))                  # 先有一个完整的旧版本
    # Windows 的 venv 里 python.exe 只是个启动器，杀掉它杀不到真正的子进程，所以直接用基础解释器
    exe = getattr(sys, "_base_executable", sys.executable)
    p = subprocess.Popen([exe, __file__, "--child", mode, str(path)],
                         stdout=subprocess.PIPE, text=True)
    p.stdout.readline()                               # 等子进程准备好
    wait = rng.uniform(0.2, 0.6)
    time.sleep(wait)
    p.kill()                                          # Linux 上是 SIGKILL，Windows 上是 TerminateProcess
    p.wait()
    saves = [line.split()[1:] for line in p.stdout.read().split("\n") if line]
    p.stdout.close()
    state, v, frac = check(path)
    return {"kill_ms": round(wait * 1000), "state": state, "version": v, "frac": round(frac, 3),
            "tmp": path.with_name(path.name + ".tmp").exists(),
            "retry": [int(s[0]) for s in saves], "times": [[float(x) for x in s[1:]] for s in saves]}


def median(xs):
    xs = sorted(xs)
    return (xs[len(xs) // 2] + xs[(len(xs) - 1) // 2]) / 2


def main():
    rng = random.Random(42)
    out = {"size_mib": SIZE // 2**20, "compute_ms": COMPUTE * 1000, "n": N}
    print(f"1) 检查点 {SIZE // 2**20} MiB，每算 {COMPUTE * 1000:.0f} 毫秒存一次；"
          f"在随机时刻强行结束，各试 {N} 次")
    for mode, name in MODES.items():
        rows = []
        for _ in range(N):
            with tempfile.TemporaryDirectory() as d:
                rows.append(trial(mode, rng, Path(d)))
        times = [t for r in rows for t in r["times"]]
        cycle = [b[0] - a[0] for r in rows for a, b in zip(r["times"], r["times"][1:])]
        retry = [x for r in rows for x in r["retry"]]
        med = [median(col) for col in list(zip(*times))[1:]]
        cnt = {s: sum(r["state"] == s for r in rows) for s in ("完整", "损坏", "不存在")}
        tmp = sum(r["tmp"] for r in rows)
        out[mode] = {"rows": [{k: r[k] for k in ("kill_ms", "state", "version", "frac", "tmp")}
                              for r in rows],
                     "write_ms": round(med[0], 1), "fsync_ms": round(med[1], 1),
                     "replace_ms": round(med[2], 1), "cycle_ms": round(median(cycle), 1),
                     "saves": len(times), "retried": sum(x > 0 for x in retry),
                     "max_retry": max(retry), "bad": cnt["损坏"], "tmp": tmp}
        print(f"{name}：完整 {cnt['完整']}，损坏 {cnt['损坏']}，不存在 {cnt['不存在']}"
              + (f"；留下 .tmp {tmp} 次" if mode != "direct" else ""))
        parts = f"写入 {med[0]:.1f}" + (f" + fsync {med[1]:.1f}" if mode == "fsync" else "") \
            + (f" + replace {med[2]:.1f}" if mode != "direct" else "")
        print(f"  共存了 {len(times)} 次，每次（中位数）：{parts} 毫秒"
              + (f"；一轮“算+存” {median(cycle):.0f} 毫秒" if mode == "direct" else ""))
        if mode != "direct":
            print(f"  其中 {out[mode]['retried']} 次 replace 遇到文件被占用，等一会儿再试，"
                  f"最多试了 {max(retry)} 次")
        for r in [r for r in rows if r["state"] == "损坏"][:3]:
            print(f"  例：第 {r['kill_ms']} 毫秒被杀，版本 {r['version'] or '?'} "
                  f"只写了 {r['frac']:.0%}")
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        child(sys.argv[2], sys.argv[3])
    else:
        main()
