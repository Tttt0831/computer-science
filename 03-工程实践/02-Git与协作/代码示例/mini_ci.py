"""从零写一个持续集成：把指定提交的代码导出到一个干净的临时目录，依次运行检查步骤。
在仓库目录里运行：python mini_ci.py 提交或分支...
每个步骤都在全新的目录里跑，不受你工作区里没提交的文件影响。
设置环境变量 MINI_CI_JSON=文件名，结果会追加到这个 JSON 文件里（网页可视化用）。
"""
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import time


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, check=True).stdout


def steps(files):
    """流水线：先检查语法，再跑单元测试。任何一步失败，后面的就不跑了。"""
    py = [f for f in files if f.endswith(".py")]
    return [("语法检查", [sys.executable, "-B", "-m", "py_compile", *py]),
            ("单元测试", [sys.executable, "-B", "-m", "unittest", "-q"])]


def run(rev):
    """对一个提交跑一遍流水线，返回每一步的结果。"""
    sha = git("rev-parse", "--short", rev).decode().strip()
    files = git("ls-tree", "-r", "--name-only", rev).decode().split()
    results = []
    with tempfile.TemporaryDirectory() as d:
        with tarfile.open(fileobj=io.BytesIO(git("archive", rev))) as tar:
            tar.extractall(d, filter="data")         # 只有提交过的文件
        for name, cmd in steps(files):
            t0 = time.perf_counter()
            r = subprocess.run(cmd, cwd=d, capture_output=True, text=True,
                               encoding="utf-8", errors="replace")
            ms = (time.perf_counter() - t0) * 1000
            lines = (r.stderr or r.stdout).strip().splitlines() or [""]
            err = next((ln for ln in reversed(lines) if "Error" in ln), lines[-1])
            results.append({"step": name, "ok": r.returncode == 0, "ms": round(ms),
                            "error": "" if r.returncode == 0 else err.strip()})
            if r.returncode:
                break
    return sha, results


if __name__ == "__main__":
    table = []
    for rev in sys.argv[1:]:
        sha, res = run(rev)
        ok = all(r["ok"] for r in res)
        cells = "  ".join(f"{r['step']} {'通过' if r['ok'] else '失败'}" for r in res)
        print(f"{rev:<10} {sha}  {cells}  → {'绿' if ok else '红'}")
        for r in res:
            if r["error"]:
                print(f"{'':<19}{r['error']}")
        table.append({"rev": rev, "sha": sha, "ok": ok, "steps": res})
    out = os.environ.get("MINI_CI_JSON")
    if out:
        old = json.load(open(out, encoding="utf-8")) if os.path.exists(out) else []
        with open(out, "w", encoding="utf-8") as f:
            json.dump(old + [table], f, ensure_ascii=False)
