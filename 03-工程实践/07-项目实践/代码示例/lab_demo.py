"""把 lab/v0 到 lab/v6 依次跑一遍，打印每个版本解决了什么、还剩什么问题。
v0 到 v3 不写文件，就在原地运行；v4 以后会写 runs/、artifacts/、releases/，
所以先复制到临时目录（数据清单里的相对路径改成绝对路径），跑完删掉。
运行：python lab_demo.py [out.json]
大约两三分钟；量延迟的部分请在机器空闲时跑"""
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.join(HERE, "lab")
OUT = {}


def run(args, cwd, **env):
    e = dict(os.environ, PYTHONIOENCODING="utf-8", **env)
    t0 = time.perf_counter()
    r = subprocess.run([sys.executable, *args], cwd=cwd, env=e, capture_output=True,
                       text=True, encoding="utf-8")
    return r.stdout + r.stderr, r.returncode, time.perf_counter() - t0


def acc(text):
    return float(re.findall(r"准确率 ([\d.]+)%", text)[-1])


def width(s):
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in s)


def wrap(line, limit=80):
    """太长的行在 limit 之前最后一个逗号、冒号或空格处折开，续行缩进 6 格。"""
    out = []
    while width(line) > limit:
        cut, w = 0, 0
        for i, c in enumerate(line):
            w += width(c)
            if w > limit:
                break
            if c in "，；：、 " or line[i:i + 2] == ": ":
                cut = i + 1
        if cut < 10:
            break
        out.append(line[:cut].rstrip())
        line = "      " + line[cut:].lstrip()
    return out + [line]


def show(cmd, text, keep=None):
    print(f"   $ {cmd}")
    for line in text.strip().splitlines()[-keep if keep else 0:]:
        for piece in wrap(line):
            print("   " + piece)


def copy(v, tmp):
    """复制一个版本到 tmp/lab/<版本>，把 data.json 里的相对路径改成绝对路径；
    再把 data/ 复制到 tmp/data，和原来的目录结构一样
    （traffic.py 要用 ../../data）。"""
    dst = os.path.join(tmp, "lab", v)
    shutil.copytree(os.path.join(LAB, v), dst,
                    ignore=shutil.ignore_patterns("__pycache__"))
    if not os.path.exists(os.path.join(tmp, "data")):
        shutil.copytree(os.path.join(HERE, "data"), os.path.join(tmp, "data"))
    with open(os.path.join(LAB, v, "data.json"), encoding="utf-8") as f:
        man = json.load(f)
    man["path"] = os.path.normpath(os.path.join(LAB, v, man["path"]))
    with open(os.path.join(dst, "data.json"), "w", encoding="utf-8") as f:
        json.dump(man, f, ensure_ascii=False)
    return dst


def patch(root, f, old, new):
    p = os.path.join(root, f)
    with open(p, encoding="utf-8") as fh:
        s = fh.read()
    assert s.count(old) == 1, (f, old)
    with open(p, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(s.replace(old, new))


def failed_tests(text):
    return [ln.split()[1] for ln in text.splitlines()
            if ln.startswith(("FAIL:", "ERROR:"))]


def part_v0():
    print("1) v0 一个脚本：在它自己的目录里运行三次，再从上一级目录运行一次")
    d = os.path.join(LAB, "v0")
    accs = []
    for _ in range(3):
        out, _, _ = run(["train.py"], d)
        accs.append(acc(out))
        show("python train.py", out)
    out, code, _ = run([os.path.join("v0", "train.py")], LAB)
    err = out.strip().splitlines()[-1]
    show("python v0/train.py", err)
    OUT["v0"] = {"runs": accs, "err": err}


def part_v1():
    print("2) v1 配置与种子：运行两次结果一样；换 10 个种子；参数写错")
    d = os.path.join(LAB, "v1")
    for _ in range(2):
        out, _, _ = run(["train.py"], d)
        show("python train.py", out, 1)
    first = acc(out)
    seeds = []
    for s in range(10):
        out, _, _ = run(["train.py", "--set", f"seed={s}"], d)
        seeds.append(acc(out))
    print(f"   seed=0…9：准确率从 {min(seeds)}% 到 {max(seeds)}%，"
          f"平均 {statistics.mean(seeds):.1f}%")
    bad = []
    for arg in ("aplha=0.5", "alpha=x"):
        out, code, _ = run(["train.py", "--set", arg], d)
        bad.append(out.strip())
        show(f"python train.py --set {arg}", out)
    OUT["v1"] = {"acc": first, "seeds": seeds, "bad": bad}


def part_v2(tmp):
    print("3) v2 数据清单与划分：按章划分和随机划分；换 10 个种子；数据被改动")
    d = os.path.join(LAB, "v2")
    out, _, _ = run(["train.py"], d)
    show("python train.py", out)
    chapter = acc(out)
    out, _, _ = run(["train.py", "--set", "split=random"], d)
    show("python train.py --set split=random", out, 1)
    random_ = acc(out)
    seeds = []
    for s in range(10):
        out, _, _ = run(["train.py", "--set", f"seed={s}"], d)
        seeds.append(acc(out))
    print(f"   按章，seed=0…9：准确率从 {min(seeds)}% 到 {max(seeds)}%，"
          f"平均 {statistics.mean(seeds):.1f}%")
    w = copy("v2", tmp)
    with open(os.path.join(w, "data.json"), encoding="utf-8") as f:
        man = json.load(f)
    changed = os.path.join(tmp, "changed.jsonl")
    with open(man["path"], encoding="utf-8") as f:
        lines = f.readlines()
    lines[100] = lines[100].replace("。", "，", 1)
    with open(changed, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(lines)
    man["path"] = changed
    with open(os.path.join(w, "data.json"), "w", encoding="utf-8") as f:
        json.dump(man, f, ensure_ascii=False)
    out, _, _ = run(["train.py"], w)
    print("   把第 101 行的一个句号改成逗号，清单不改：")
    show("python train.py", out, 1)
    grid = json.loads(run(["-c", CHAPTERS], d)[0])
    OUT["v2"] = {"chapter": chapter, "random": random_, "seeds": seeds,
                 "tamper": out.strip().splitlines()[-1], **grid}


CHAPTERS = """
import json
from clf import config, data
cfg = config.load('config.json')
rows, _ = data.load(cfg['data'])
n = {}
for r in rows:
    n.setdefault(r['course'], {}).setdefault(r['chapter'], 0)
    n[r['course']][r['chapter']] += 1
test = []
for seed in range(10):
    te = data.split(rows, 'chapter', seed)[1]
    test.append({r['course']: r['chapter'] for r in te})
print(json.dumps({'counts': n, 'test_ch': test}, ensure_ascii=False))
"""


BUGS = [("词表用 list(set(...))，没有排序", "clf/model.py",
         "self.vocab = sorted({g for d in docs for g in d})",
         "self.vocab = list({g for d in docs for g in d})"),
        ("平滑的分母用了每一类自己的词表大小", "clf/model.py",
         "den = counts.sum(1) + self.alpha * V",
         "den = counts.sum(1) + self.alpha * (counts > 0).sum(1)"),
        ("切 n-gram 时少切最后一个", "clf/model.py",
         "for i in range(len(t) - n + 1)]", "for i in range(len(t) - n)]")]

CUT = ('text = body["text"]\n',
       'text = body["text"][:128]   # 为了控制延迟\n')


def part_v3(tmp):
    print("4) v3 测试：模型改写成 NumPy，跑全部测试")
    d = os.path.join(LAB, "v3")
    out, code, secs = run(["train.py"], d)
    show("python train.py", out)
    base = acc(out)
    t_out, code, secs = run(["-m", "unittest"], d)
    n = re.search(r"Ran (\d+) tests", t_out).group(1)
    show("python -m unittest", "\n".join(t_out.strip().splitlines()[-3:]))
    print("5) v3 测试：第一次改写时可能犯的三个错，各自让准确率和测试怎样变化")
    rows = [{"name": "正确的改写", "acc": base, "failed": []}]
    for name, f, old, new in BUGS:
        w = copy("v3", os.path.join(tmp, f"bug{len(rows)}"))
        patch(w, f, old, new)
        a = acc(run(["train.py"], w)[0])
        failed = failed_tests(run(["-m", "unittest"], w)[0])
        rows.append({"name": name, "acc": a, "failed": failed})
    for r in rows:
        names = "、".join(x.split("_", 1)[1] for x in r["failed"]) or "全部通过"
        print(f"   {r['name']}")
        for piece in wrap(f"      准确率 {r['acc']}%；没通过的测试：{names}"):
            print("   " + piece)
    OUT["v3"] = {"tests": int(n), "secs": secs, "bugs": rows}


TEST_ALL = """
import itertools, json, sweep, train
from clf import config, data
cfg = config.load('config.json')
rows, _ = data.load(cfg['data'])
tr, te = data.split(rows, cfg['split'], cfg['seed'], cfg['test_ratio'])
out = []
for a, n in itertools.product(sweep.GRID['alpha'], sweep.GRID['ngram']):
    c = dict(cfg, alpha=a, ngram=n)
    out.append([a, n, train.accuracy(te, train.fit_predict(c, tr, te))])
print(json.dumps(out))
"""


def part_v4(tmp):
    print("6) v4 实验记录：跑一次、再跑一次；20 组参数；列表比较")
    w = copy("v4", tmp)
    for _ in range(2):
        out, _, _ = run(["train.py"], w)
        show("python train.py", out)
    out, _, s1 = run(["sweep.py"], w)
    show("python sweep.py", out)
    out, _, s2 = run(["sweep.py"], w)
    show("python sweep.py", out)
    out, _, _ = run(["compare.py", "--all"], w)
    show("python compare.py", "\n".join(out.strip().splitlines()[:8]))
    print("   ……（后面还有 13 行）")
    recs = []
    for p in sorted(os.listdir(os.path.join(w, "runs"))):
        with open(os.path.join(w, "runs", p, "record.json"), encoding="utf-8") as f:
            r = json.load(f)
        recs.append({"alpha": r["config"]["alpha"], "ngram": r["config"]["ngram"],
                     "acc": r["metrics"]["acc"], "folds": r["metrics"]["folds"]})
    best = max(recs, key=lambda r: r["acc"])
    print("7) v4 实验记录：测试集只用一次；如果拿测试集挑参数会怎样")
    out, _, _ = run(["train.py", "--final"], w)
    show("python train.py --final", out, 1)
    ng = "[" + ",".join(map(str, best["ngram"])) + "]"
    out, _, _ = run(["train.py", "--final", "--set",
                     f"alpha={best['alpha']}", f"ngram={ng}"], w)
    show(f"python train.py --final --set alpha={best['alpha']} ngram={ng}", out, 1)
    chosen = acc(out)
    t_all = json.loads(run(["-c", TEST_ALL], w)[0])
    tb = max(t_all, key=lambda x: x[2])
    print("   20 组参数都在测试集上评估（不该这样做）：最好的是 "
          f"alpha={tb[0]:g} ngram={tb[1]}，{tb[2]:.1%}")
    print(f"   按验证集挑的那组在测试集上是 {chosen}%；20 组的测试集准确率从 "
          f"{min(x[2] for x in t_all):.1%} 到 {tb[2]:.1%}")
    OUT["v4"] = {"runs": recs, "sweep_secs": s1, "cached_secs": s2, "chosen": best,
                 "chosen_test": chosen, "test_all": t_all}


def part_v5(tmp):
    print("8) v5 推理服务：导出制品")
    w = copy("v5", tmp)
    out, _, _ = run(["export.py"], w)
    show("python export.py", out)
    art = re.search(r"制品 (\S+)，", out).group(1)
    temp = float(re.search(r"温度 T = ([\d.]+)", out).group(1))
    print("9) v5 推理服务：冒烟测试")
    smoke, _, _ = run(["smoke.py", art], w)
    show(f"python smoke.py {art}", smoke)
    print("10) v5 推理服务：服务里悄悄把输入截到前 128 个字，冒烟测试会怎样")
    patch(w, "serve.py", *CUT)
    skew, code, _ = run(["smoke.py", art], w)
    show(f"python smoke.py {art}", "\n".join(ln for ln in skew.strip().splitlines()
                                             if "不同" in ln or "冒烟" in ln))
    patch(w, "serve.py", *CUT[::-1])
    lat = run(["-c", LATENCY.replace("ART", art)], w)[0]
    print("   同一个服务，客户端给 socket 设 10 秒超时和不设超时，"
          "各发测试集的 599 段：")
    for line in lat.strip().splitlines():
        print("   " + line)
    nums = lambda t: [float(x) for x in re.findall(r"p\d+ ([\d.]+)", t)]
    calib = json.loads(run(["-c", CALIB.replace("ART", art)], w)[0])
    OUT["v5"] = {"export": out.strip().splitlines(), "temperature": temp,
                 "calib": calib, "smoke": smoke.strip().splitlines(),
                 "skew": skew.strip().splitlines(),
                 "latency": [nums(x) for x in lat.strip().splitlines()]}


CALIB = """
import json
import numpy as np
from clf import artifact, config, data
nb, man = artifact.load('ART')
cfg = config.load('config.json')
rows = data.load(cfg['data'])[0]
test = data.split(rows, cfg['split'], cfg['seed'], cfg['test_ratio'])[1]
out = []
for r in test:
    s = nb.scores(r['text'])
    raw = 1 / np.exp(s - s.max()).sum()
    p = nb.proba(r['text'])
    right = nb.labels[int(p.argmax())] == r['course']
    cut = nb.predict(r['text'][:128]) != nb.predict(r['text'])
    out.append([round(float(raw), 4), round(float(p.max()), 4), int(right),
                len(r['text']), int(cut)])
print(json.dumps(out))
"""

LATENCY = """
import subprocess, sys, time
import smoke
from clf import config, data
cfg = config.load('config.json')
rows = data.load(cfg['data'])[0]
test = data.split(rows, cfg['split'], cfg['seed'], cfg['test_ratio'])[1]
p = subprocess.Popen([sys.executable, 'serve.py', 'ART', '--port', '0'],
                     stdout=subprocess.PIPE, text=True)
base = 'http://127.0.0.1:' + p.stdout.readline().split(':')[-1].strip()
for name, to in [('不设超时', None), ('超时 10 秒', 10)]:
    lat = []
    for r in test:
        t = time.perf_counter()
        smoke.call(base + '/predict', {'text': r['text']}, timeout=to)
        lat.append((time.perf_counter() - t) * 1000)
    print(f"{name}：p50 {smoke.pct(lat, .5):.2f}  p90 {smoke.pct(lat, .9):.2f}  "
          f"p99 {smoke.pct(lat, .99):.2f} 毫秒")
p.terminate(); p.wait()
"""

CI_CHANGES = [
    ("第一次运行", []),
    ("config.json 里 ngram 改成 [1]",
     [("config.json", '"ngram": [1, 2, 3]', '"ngram": [1]')]),
    ("manifest 里记下构建时间", [
        ("export.py", "import os\nimport sys\n",
         "import os\nimport sys\nimport time\n"),
        ("export.py", 'meta = {"data": digest,',
         'meta = {"built_at": time.strftime("%Y-%m-%d %H:%M:%S"), '
         '"data": digest,')]),
    ("服务里把输入截到前 128 个字", [("serve.py", *CUT)]),
    ("切 n-gram 时少切最后一个",
     [("clf/model.py", "for i in range(len(t) - n + 1)]",
       "for i in range(len(t) - n)]")]),
]

FLAGS = """
import json, traffic
print(json.dumps([n for _, n in traffic.requests()]))
"""


def part_v6(tmp):
    print("11) v6 监控：带日志开服务，发三段流量（新内容 0%、30%、70%），再看监控")
    w = copy("v6", tmp)
    out, _, _ = run(["export.py"], w)
    art = re.search(r"制品 (\S+)，", out).group(1)
    out, _, _ = run(["traffic.py", art], w)
    show(f"python traffic.py {art}", out)
    mon, _, _ = run(["monitor.py", "logs/requests.jsonl", art], w)
    show(f"python monitor.py logs/requests.jsonl {art}", mon)
    flags = json.loads(run(["-c", FLAGS], w)[0])
    with open(os.path.join(w, "logs", "requests.jsonl"), encoding="utf-8") as f:
        log = [json.loads(line) for line in f]
    with open(os.path.join(w, art, "manifest.json"), encoding="utf-8") as f:
        prof = json.load(f)["profile"]
    labels = sorted(prof["classes"])
    OUT["v6"] = {"profile": prof, "labels": labels,
                 "log": [[labels.index(r["course"]), round(r["confidence"], 3),
                          int(n)] for r, n in zip(log, flags)],
                 "monitor": mon.strip().splitlines()}
    print("12) v6 持续集成：先正常跑一次并发布，再试四种有问题的改动，"
          "每次都从正常的代码改起")
    fresh = os.path.join(tmp, "lab", "v6-fresh")
    shutil.copytree(w, fresh, ignore=shutil.ignore_patterns(
        "releases", "build", "logs", "artifacts"))
    runs_ = []
    for name, edits in CI_CHANGES:
        for item in os.listdir(fresh):                          # 恢复成正常的代码
            src, dst = os.path.join(fresh, item), os.path.join(w, item)
            if os.path.isdir(src):
                shutil.rmtree(dst, ignore_errors=True)
                shutil.copytree(src, dst)
            else:
                shutil.copy2(src, dst)
        for f, old, new in edits:
            patch(w, f, old, new)
        out, code, secs = run(["ci.py"], w)
        print(f"   ── {name}")
        show("python ci.py", out)
        runs_.append({"name": name, "lines": out.strip().splitlines(),
                      "ok": code == 0})
    rel = sorted(x for x in os.listdir(os.path.join(w, "releases")))
    print(f"   releases/ 里现在有：{'  '.join(rel)}")
    OUT["v6"]["ci"] = runs_


def main():
    tmp = tempfile.mkdtemp()
    try:
        part_v0()
        part_v1()
        part_v2(tmp)
        part_v3(tmp)
        part_v4(tmp)
        part_v5(tmp)
        part_v6(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        for v in os.listdir(LAB):                    # 原地运行留下的缓存
            for sub in ("__pycache__", os.path.join("clf", "__pycache__"),
                        os.path.join("tests", "__pycache__")):
                shutil.rmtree(os.path.join(LAB, v, sub), ignore_errors=True)
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w", encoding="utf-8") as f:
            json.dump(OUT, f, ensure_ascii=False)


if __name__ == "__main__":
    main()
