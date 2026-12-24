"""持续集成：改了代码或配置以后，从头到尾跑一遍，每一步都通过才发布。
  1 单元测试  python -m unittest
  2 构建      export.py：训练、在测试集上评估、导出制品到 build/a/
  3 质量门槛  测试集准确率不低于 MIN_ACC，也不比正在用的版本低 MAX_DROP 以上
  4 可复现    换一个哈希种子，在另一个进程里再构建一次（build/b/），逐个文件比
  5 冒烟测试  smoke.py：真的把服务启动起来，逐段核对
  6 发布      复制到 releases/<编号>/，releases/CURRENT 改成它，只留最近 3 个版本
任何一步失败就停下：后面的不跑，什么都不发布。
运行：python ci.py"""
import json
import os
import re
import shutil
import subprocess
import sys
import time

from clf.artifact import sha256

HERE = os.path.dirname(os.path.abspath(__file__))
REL = os.path.join(HERE, "releases")
MIN_ACC, MAX_DROP, KEEP = 0.40, 0.01, 3


def py(args, **env):
    e = dict(os.environ, PYTHONIOENCODING="utf-8", **env)
    return subprocess.run([sys.executable, *args], cwd=HERE, env=e,
                          capture_output=True, text=True, encoding="utf-8")


def manifest(art):
    with open(os.path.join(art, "manifest.json"), encoding="utf-8") as f:
        return json.load(f)


def current():
    path = os.path.join(REL, "CURRENT")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return f.read().strip()


def build(sub, seed):
    r = py(["export.py", "--out", os.path.join("build", sub)], PYTHONHASHSEED=seed)
    m = re.search(r"制品 (\S+)，", r.stdout)
    if r.returncode or not m:
        raise RuntimeError((r.stderr.strip().splitlines() or ["构建失败"])[-1])
    return os.path.join(HERE, m.group(1))


def step_tests(ctx):
    r = py(["-m", "unittest"])
    lines = r.stderr.splitlines()
    ran = next((ln for ln in lines if ln.startswith("Ran ")), "Ran 0").split()[1]
    if r.returncode:
        failed = [ln.split()[1] for ln in lines
                  if ln.startswith(("FAIL:", "ERROR:"))]
        return False, f"{ran} 个测试里 {len(failed)} 个没过：{', '.join(failed)}"
    return True, f"{ran} 个测试全部通过"


def step_build(ctx):
    ctx["art"] = build("a", "1")
    ctx["man"] = manifest(ctx["art"])
    acc = ctx["man"]["metrics"]["test_acc"]
    return True, f"制品 {os.path.basename(ctx['art'])}，测试集准确率 {acc:.1%}"


def step_gate(ctx):
    acc = ctx["man"]["metrics"]["test_acc"]
    if acc < MIN_ACC:
        return False, f"准确率 {acc:.1%}，低于底线 {MIN_ACC:.0%}"
    cur = current()
    if cur:
        old = manifest(os.path.join(REL, cur))["metrics"]["test_acc"]
        if acc < old - MAX_DROP:
            drop = (old - acc) * 100
            return False, (f"准确率 {acc:.1%}，比正在用的 {cur} 的 {old:.1%} "
                           f"低了 {drop:.1f} 个百分点")
        return True, f"{acc:.1%}，正在用的版本是 {old:.1%}"
    return True, f"{acc:.1%}，还没有发布过的版本，只看底线 {MIN_ACC:.0%}"


def step_repro(ctx):
    other = build("b", "2")
    a, b = ctx["art"], other
    names = sorted(set(os.listdir(a)) | set(os.listdir(b)))
    digest = lambda p: sha256(p) if os.path.exists(p) else None
    diff = [n for n in names
            if digest(os.path.join(a, n)) != digest(os.path.join(b, n))]
    if diff or os.path.basename(a) != os.path.basename(b):
        return False, f"两次构建不一样：{', '.join(diff) or '编号不同'}"
    return True, f"两次构建的 {len(names)} 个文件逐字节相同"


def step_smoke(ctx):
    r = py(["smoke.py", ctx["art"]])
    lines = r.stdout.strip().splitlines()
    if r.returncode:
        err = r.stderr.strip().splitlines() or ["没有输出"]
        return False, lines[-1] if lines else err[-1]
    lat = next((ln for ln in lines if ln.startswith("延迟")), "")
    p50 = lat.replace("延迟（毫秒）：", "延迟 ").split("  p90")[0]
    return True, "服务和离线结果逐段一致；" + p50 + " 毫秒"


def step_release(ctx):
    rid = os.path.basename(ctx["art"])
    os.makedirs(REL, exist_ok=True)
    dst = os.path.join(REL, rid)
    if not os.path.exists(dst):
        shutil.copytree(ctx["art"], dst)
    prev = current()
    tmp = os.path.join(REL, "CURRENT.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(rid + "\n")
    os.replace(tmp, os.path.join(REL, "CURRENT"))    # 一步换过去，不会只写了一半
    hist_path = os.path.join(REL, "HISTORY")
    hist = []
    if os.path.exists(hist_path):
        with open(hist_path, encoding="utf-8") as f:
            hist = f.read().split()
    hist = [h for h in hist if h != rid] + [rid]
    with open(hist_path, "w", encoding="utf-8") as f:
        f.write("\n".join(hist) + "\n")
    for old in hist[:-KEEP]:
        shutil.rmtree(os.path.join(REL, old), ignore_errors=True)
    kept = hist[-KEEP:]
    was = f"（上一个 {prev}）" if prev and prev != rid else ""
    return True, f"CURRENT → {rid}{was}，保留 {len(kept)} 个版本"


STEPS = [("单元测试", step_tests), ("构建", step_build), ("质量门槛", step_gate),
         ("可复现", step_repro), ("冒烟测试", step_smoke), ("发布", step_release)]


def main():
    shutil.rmtree(os.path.join(HERE, "build"), ignore_errors=True)
    ctx, t_all = {}, time.perf_counter()
    for i, (name, fn) in enumerate(STEPS, 1):
        t0 = time.perf_counter()
        try:
            ok, msg = fn(ctx)
        except RuntimeError as e:
            ok, msg = False, str(e)
        mark = "通过" if ok else "失败"
        secs = time.perf_counter() - t0
        label = name.ljust(4, chr(0x3000))
        print(f"[{i}/{len(STEPS)}] {label}  {mark}  {msg}（{secs:.1f} 秒）")
        if not ok:
            print(f"停在第 {i} 步，没有发布；正在用的版本仍是 {current() or '无'}")
            sys.exit(1)
    print(f"全部通过，用时 {time.perf_counter() - t_all:.0f} 秒")


if __name__ == "__main__":
    main()
