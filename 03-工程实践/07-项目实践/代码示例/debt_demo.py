"""第 2 章的数字：上线以后的维护。
1) 牵一发而动全身：总准确率差不多的两个模型，逐段看差多少；
   去掉一门课，别的课的预测变不变
2) 模型代码只是一小块：lab/v6 里各部分代码的行数，以及 v0 到 v6 的增长
3) 反馈回路：拿模型自己的预测当新数据的标签，再训练
4) 来了新的课：旧模型在新内容上怎样；加上新类别、重新训练以后怎样
5) 从制品生成的模型说明（model card）
分类器用 lab/v6 的代码。
运行：python debt_demo.py [out.json]"""
import glob
import json
import os
import shutil
import sys
import tempfile
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.join(HERE, "lab")
sys.path.insert(0, os.path.join(LAB, "v6"))
from clf import artifact, config, data, model   # noqa: E402
import baselines_demo                            # noqa: E402
import export                                    # noqa: E402

PARTS = [("模型", ["clf/model.py"]),
         ("数据与划分", ["clf/data.py", "data.json"]),
         ("配置", ["clf/config.py", "config.json"]),
         ("训练与实验记录", ["train.py", "clf/runs.py", "sweep.py", "compare.py"]),
         ("导出与服务", ["export.py", "clf/artifact.py", "serve.py"]),
         ("测试", ["tests/*.py", "smoke.py", "clf/reference.py"]),
         ("监控", ["monitor.py", "traffic.py"]), ("持续集成", ["ci.py"])]


def fit(rows, ngram, alpha, labels=None, T=1.0):
    y = labels or [r["course"] for r in rows]
    return model.NaiveBayes(ngram, alpha, T).fit([r["text"] for r in rows], y)


def acc(m, rows):
    return float(np.mean([m.predict(r["text"]) == r["course"] for r in rows]))


def lines(path):
    with open(path, encoding="utf-8") as f:
        return sum(1 for ln in f if ln.strip())


def pad(s, n):
    return s + " " * (n - sum(2 if ord(c) > 0x2E7F else 1 for c in s))


def part_cace(cfg, train, test, out):
    print("1) 牵一发而动全身")
    a = fit(train, cfg["ngram"], cfg["alpha"])
    b = fit(train, [1, 2], 0.1)
    pa = [a.predict(r["text"]) for r in test]
    pb = [b.predict(r["text"]) for r in test]
    diff = sum(x != y for x, y in zip(pa, pb))
    print(f"   alpha 0.3、1 到 3 字：{acc(a, test):.1%}    "
          f"alpha 0.1、1 到 2 字：{acc(b, test):.1%}")
    ra = sum(p == r["course"] for p, r in zip(pa, test))
    rb = sum(p == r["course"] for p, r in zip(pb, test))
    print(f"   答对的段数是 {ra} 和 {rb}，只差 {abs(ra - rb)} 段；"
          f"可 {len(test)} 段里有 {diff} 段（{diff / len(test):.0%}）的预测不一样")
    per = []
    for c in sorted({r["course"] for r in test}):
        idx = [i for i, r in enumerate(test) if r["course"] == c]
        ca = sum(pa[i] == c for i in idx) / len(idx)
        cb = sum(pb[i] == c for i in idx) / len(idx)
        per.append([c, ca, cb])
    up = sorted(per, key=lambda x: x[2] - x[1])

    def fmt(items):
        return "、".join(f"{c} {(y - x) * 100:+.0f}" for c, x, y in items)
    print("   换成后者，各门课的准确率（百分点）：")
    print("      变差最多 " + fmt(up[:2]))
    print("      变好最多 " + fmt(up[-2:][::-1]))
    drop = "部署与推理"
    d = fit([r for r in train if r["course"] != drop], cfg["ngram"], cfg["alpha"])
    others = [(r, p) for r, p in zip(test, pa) if r["course"] != drop and p != drop]
    changed = sum(d.predict(r["text"]) != p for r, p in others)
    print(f"   训练时去掉“{drop}”这门课：原本没被预测成它的 {len(others)} 段里，")
    print(f"      只有 {changed} 段的预测变了（朴素贝叶斯每一类的参数各算各的）")
    out["cace"] = {"acc_a": acc(a, test), "acc_b": acc(b, test), "diff": diff,
                   "n": len(test), "per": per, "drop": drop,
                   "others": len(others), "changed": changed}


def part_code(out):
    print("2) lab/v6 里各部分的代码行数（不算空行）")
    root = os.path.join(LAB, "v6")
    parts = []
    for name, pats in PARTS:
        files = [p for pat in pats for p in glob.glob(os.path.join(root, pat))]
        parts.append([name, sum(lines(p) for p in files)])
    total = sum(n for _, n in parts)
    for name, n in parts:
        print(f"   {pad(name, 16)}{n:>5} 行  {'█' * round(n / total * 60)}")
    print(f"   合计 {total} 行；模型本身 {parts[0][1]} 行，"
          f"占 {parts[0][1] / total:.0%}")
    growth = []
    for v in sorted(os.listdir(LAB)):
        pat = os.path.join(LAB, v, "**", "*")
        files = [p for p in glob.glob(pat, recursive=True)
                 if p.endswith((".py", ".json")) and "__pycache__" not in p]
        growth.append([v, len(files), sum(lines(p) for p in files)])
    print("   各版本的文件数和行数：")
    print("      " + "   ".join(f"{v} {n} 个 {k} 行" for v, n, k in growth[:4]))
    print("      " + "   ".join(f"{v} {n} 个 {k} 行" for v, n, k in growth[4:]))
    out["code"] = {"parts": parts, "growth": growth}


def part_feedback(cfg, train, test, out):
    print("3) 反馈回路：训练集里每门课再拿出一章当“上线后新来的数据”，"
          "看它怎样得到标签")
    chs = {}
    for r in train:
        chs.setdefault(r["course"], set()).add(r["chapter"])
    pool_ch = {c: min(s, key=lambda ch: data.bucket(f"{c}#{ch}#pool", 0))
               for c, s in chs.items()}
    pool = [r for r in train if r["chapter"] == pool_ch[r["course"]]]
    base = [r for r in train if r["chapter"] != pool_ch[r["course"]]]
    base_y = [r["course"] for r in base]
    m0 = fit(base, cfg["ngram"], cfg["alpha"])
    human = fit(base + pool, cfg["ngram"], cfg["alpha"])
    rows = [["只用原来的数据", acc(m0, test)], ["新数据由人来标", acc(human, test)]]
    m, first, hist = m0, None, []
    for k in range(5):
        lab = [m.predict(r["text"]) for r in pool]
        right = np.array([x == r["course"] for x, r in zip(lab, pool)])
        first = ~right if first is None else first
        m = fit(base + pool, cfg["ngram"], cfg["alpha"], base_y + lab)
        hist.append([k + 1, float(right.mean()), acc(m, test)])
    kept = float((first & ~right).sum() / first.sum())
    self_acc = float(np.mean([m.predict(r["text"]) == x
                              for r, x in zip(pool, lab)]))
    rows.append(["用模型自己的预测当标签（5 轮）", hist[-1][2]])
    scores, ys = [], []                     # 温度只用来排“有没有把握”
    for tr, va in data.folds(train, cfg["cv_folds"], cfg["seed"]):
        f = fit(tr, cfg["ngram"], cfg["alpha"])
        scores += [f.scores(r["text"]) for r in va]
        ys += [f.labels.index(r["course"]) for r in va]
    T = export.fit_temperature(scores, ys)
    m0.temperature = T
    conf = np.array([m0.proba(r["text"]).max() for r in pool])
    low = conf <= np.median(conf)
    lab = [r["course"] if lo else m0.predict(r["text"]) for r, lo in zip(pool, low)]
    half = fit(base + pool, cfg["ngram"], cfg["alpha"], base_y + lab)
    label_acc = float(np.mean([x == r["course"] for x, r in zip(lab, pool)]))
    rows.append(["只人工复核没把握的一半", acc(half, test)])
    for name, a in rows:
        print(f"   {pad(name, 34)}测试集 {a:.1%}")
    print(f"   新数据 {len(pool)} 段；模型自己标的标签对了 {hist[0][1]:.1%}，"
          f"复核一半以后标签对了 {label_acc:.1%}")
    print(f"   第 1 轮标错的段落，5 轮以后还错着的占 {kept:.1%}；"
          "最后的模型在这批数据上")
    print(f"   和自己给的标签一致的比例是 {self_acc:.0%}："
          "拿它自己标的数据去评估，看起来完美")
    out["feedback"] = {"rows": rows, "rounds": hist, "kept": kept,
                       "self_acc": self_acc, "pool": len(pool),
                       "base": len(base), "label_acc_half": label_acc}


def part_new(cfg, train, test, out):
    print("4) 来了新的课：03-工程实践 前六门课的段落")
    path = os.path.join(HERE, "data", "new-paragraphs.jsonl")
    with open(path, encoding="utf-8") as f:
        new = [json.loads(line) for line in f]
    old = fit(train, cfg["ngram"], cfg["alpha"])
    pred = Counter(old.predict(r["text"]) for r in new)
    top = pred.most_common(3)
    print(f"   旧模型只认识 12 门课，{len(new)} 段新内容全部分错。它最常猜的是")
    print("      " + "、".join(f"{c} {n / len(new):.0%}" for c, n in top))
    new_train, new_test = data.split(new, "chapter", 0)
    rows = []
    both = fit(train + new_train, cfg["ngram"], cfg["alpha"])
    rows.append(["加上新课的全部训练章", acc(both, test), acc(both, new_test),
                 len(new_train)])
    one = {}
    for r in new_train:
        one.setdefault(r["course"], set()).add(r["chapter"])
    first = {(c, min(s)) for c, s in one.items()}
    sub = [r for r in new_train if (r["course"], r["chapter"]) in first]
    few = fit(train + sub, cfg["ngram"], cfg["alpha"])
    rows.append(["每门新课只标一章", acc(few, test), acc(few, new_test), len(sub)])
    print("   重新训练成 18 类：              旧课测试集   新课测试集   新课标注了")
    print(f"   {pad('不重新训练', 32)}{acc(old, test):>10.1%}   "
          f"{0:>10.1%}   {0:>6} 段")
    for name, a, b, n in rows:
        print(f"   {pad(name, 32)}{a:>10.1%}   {b:>10.1%}   {n:>6} 段")
    out["new"] = {"n": len(new), "top": top, "old_acc": acc(old, test),
                  "rows": rows, "new_test": len(new_test)}


CARD = """# 模型说明：课程段落分类器 {id}
用途      把一段中文课程文字归到 12 门课之一；给出前 3 个候选和置信度
不要用于  12 门课以外的内容：模型一定会从 12 门课里挑一个，而且置信度不会明显变低
数据      {rows} 段，sha256 {data}；每门课留一整章做测试（{test} 段）
模型      {ngram} 个字的 n-gram + 朴素贝叶斯，alpha {alpha}，温度 {temp:.1f}
指标      测试集准确率 {acc:.1%}；前 3 个候选命中 {top3:.1%}；关键词规则 {kw:.1%}
最弱的课  {weak}
已知问题  新章节里的专有词汇训练时没见过；“部署与推理”常被分到“性能与分布式”
代码      {code}    生成自 artifacts/{id}/manifest.json"""


def part_card(cfg, out):
    print("5) 从制品自动生成的模型说明"
          "（每次发布都重新生成，不会和实际的模型对不上）")
    rows, _ = data.load(cfg["data"])
    train, test = data.split(rows, cfg["split"], cfg["seed"], cfg["test_ratio"])
    kw_pred = baselines_demo.keywords(train, test)
    kw = float(np.mean([p == r["course"] for p, r in zip(kw_pred, test)]))
    tmp = tempfile.mkdtemp()
    try:
        art, man, _ = export.build(cfg, os.path.join(LAB, "v6"), tmp)
        nb_, man = artifact.load(art)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    P = np.array([nb_.proba(r["text"]) for r in test])
    y = np.array([nb_.labels.index(r["course"]) for r in test])
    top3 = float(np.mean([y[i] in np.argsort(-P[i])[:3] for i in range(len(y))]))
    per = {c: float(np.mean(P[y == i].argmax(1) == i))
           for i, c in enumerate(nb_.labels)}
    worst = sorted(per.items(), key=lambda kv: kv[1])[:3]
    weak = "、".join(f"{c} {a:.0%}" for c, a in worst)
    text = CARD.format(id=man["fingerprint"][:12], rows=len(rows),
                       data=man["data"][:12], test=len(test),
                       ngram="、".join(map(str, man["ngram"])), alpha=man["alpha"],
                       temp=man["temperature"], acc=man["metrics"]["test_acc"],
                       top3=top3, kw=kw, weak=weak, code=man["code"][:12])
    for line in text.splitlines():
        print("   " + line)
    out["card"] = text


def main():
    cfg = config.load(os.path.join(LAB, "v6", "config.json"))
    rows, _ = data.load(cfg["data"])
    train, test = data.split(rows, cfg["split"], cfg["seed"], cfg["test_ratio"])
    out = {}
    part_cace(cfg, train, test, out)
    part_code(out)
    part_feedback(cfg, train, test, out)
    part_new(cfg, train, test, out)
    part_card(cfg, out)
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False)


if __name__ == "__main__":
    main()
