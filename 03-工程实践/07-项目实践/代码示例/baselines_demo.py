"""第 1 章的数字：动手做模型之前，最简单的办法能做到多少；
“成功”换一种定义，数字差多少。
1) 六种办法，按章划分和随机划分各评估一次
2) 前 k 个候选里有正确答案的比例
3) 只在有把握时才自动分类：覆盖率和准确率
4) 哪些课最容易混：混淆矩阵
5) 训练数据多一些有没有用：同样的章里多一些段落，和多几章
分类器用 lab/v6 的代码；划分和 v2 以后一样，每门课留一整章做测试。
运行：python baselines_demo.py [out.json]"""
import json
import math
import os
import random
import sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "lab", "v6"))
from clf import config, data, model   # noqa: E402
import export                          # noqa: E402

# 花一个小时写的关键词表：每门课 8 个词，命中最多的那门课胜出
KEYWORDS = {c: words.split() for c, words in {
    "程序设计-Python与C++": "Python C++ 函数 变量 指针 对象 字符串 编译",
    "数据结构与算法": "数组 链表 排序 复杂度 二叉树 图 哈希 递归",
    "计算机组成原理": "CPU 指令 寄存器 缓存 流水线 总线 二进制 加法器",
    "操作系统": "进程 线程 调度 虚拟内存 页表 系统调用 文件系统 中断",
    "计算机网络": "TCP IP HTTP 协议 路由 分组 DNS 带宽",
    "数据库系统": "SQL 事务 索引 关系 查询 B+ 隔离 主键",
    "张量与自动微分": "张量 梯度 autograd backward requires_grad 形状 广播 求导",
    "模块损失与数据": "nn.Module 损失 DataLoader Dataset 参数 交叉熵 批 优化器",
    "训练验证与复现": "验证 过拟合 种子 复现 学习率 早停 评估 训练集",
    "CNN与Transformer": "卷积 注意力 Transformer CNN token 池化 位置编码 残差",
    "性能与分布式": "GPU 显存 分布式 并行 混合精度 吞吐 通信 profiler",
    "部署与推理": "部署 推理 导出 ONNX 量化 延迟 服务 TorchScript",
}.items()}


def majority(train, test):
    top = Counter(r["course"] for r in train).most_common(1)[0][0]
    return [top] * len(test)


def keywords(train, test):
    top = Counter(r["course"] for r in train).most_common(1)[0][0]
    out, hit = [], 0
    for r in test:
        t = r["text"].lower()
        score = {c: sum(t.count(k.lower()) for k in ks)
                 for c, ks in KEYWORDS.items()}
        best = max(sorted(score), key=score.get)
        hit += score[best] > 0
        out.append(best if score[best] > 0 else top)
    keywords.coverage = hit / len(test)
    return out


def centroid(train, test, ns=(1, 2)):
    """TF-IDF 向量的类中心，按余弦相似度找最近的类。"""
    df = Counter(g for r in train for g in set(model.grams(r["text"], ns)))
    idf = {g: math.log(len(train) / n) for g, n in df.items()}

    def vec(text):
        v = Counter(g for g in model.grams(text, ns) if g in idf)
        v = {g: c * idf[g] for g, c in v.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {g: x / norm for g, x in v.items()}
    cent = {}
    for r in train:
        c = cent.setdefault(r["course"], Counter())
        c.update(vec(r["text"]))
    for c, v in cent.items():
        norm = math.sqrt(sum(x * x for x in v.values()))
        cent[c] = {g: x / norm for g, x in v.items()}
    out = []
    for r in test:
        v = vec(r["text"])
        out.append(max(sorted(cent), key=lambda c: sum(
            x * cent[c].get(g, 0) for g, x in v.items())))
    return out


def nb(ngram, alpha):
    def f(train, test):
        m = model.NaiveBayes(ngram, alpha).fit([r["text"] for r in train],
                                               [r["course"] for r in train])
        return [m.predict(r["text"]) for r in test]
    return f


METHODS = [("随便猜", None), ("永远猜最多的那门课", majority),
           ("关键词规则", keywords), ("TF-IDF 最近类中心", centroid),
           ("朴素贝叶斯，单字", nb([1], 0.3)),
           ("朴素贝叶斯，1 到 3 字", nb([1, 2, 3], 0.3))]


def acc(rows, preds):
    return sum(p == r["course"] for r, p in zip(rows, preds)) / len(rows)


def pad(s, n):
    return s + " " * (n - sum(2 if ord(c) > 0x2E7F else 1 for c in s))


def main():
    cfg = config.load(os.path.join(HERE, "lab", "v6", "config.json"))
    rows, _ = data.load(cfg["data"])
    out = {}
    print("1) 六种办法：按章划分（每门课留一整章）和随机划分（逐段随机）")
    print("   办法                      按章划分   随机划分")
    splits = {how: data.split(rows, how, 0) for how in ("chapter", "random")}
    out["methods"] = []
    for name, f in METHODS:
        res = {}
        for how, (tr, te) in splits.items():
            res[how] = 1 / 12 if f is None else acc(te, f(tr, te))
        extra = (f"   （有 {keywords.coverage:.0%} 的段落命中了关键词）"
                 if f is keywords else "")
        print(f"   {pad(name, 24)}{res['chapter']:>8.1%}   "
              f"{res['random']:>8.1%}{extra}")
        out["methods"].append({"name": name, **res})
    out["kw_coverage"] = keywords.coverage

    train, test = splits["chapter"]
    scores, ys = [], []
    for tr, va in data.folds(train, cfg["cv_folds"], cfg["seed"]):
        m = model.NaiveBayes(cfg["ngram"], cfg["alpha"]).fit(
            [r["text"] for r in tr], [r["course"] for r in tr])
        scores += [m.scores(r["text"]) for r in va]
        ys += [m.labels.index(r["course"]) for r in va]
    T = export.fit_temperature(scores, ys)
    m = model.NaiveBayes(cfg["ngram"], cfg["alpha"], T).fit(
        [r["text"] for r in train], [r["course"] for r in train])
    P = np.array([m.proba(r["text"]) for r in test])
    y = np.array([m.labels.index(r["course"]) for r in test])
    order = np.argsort(-P, 1)
    topk = [float(np.mean([y[i] in order[i, :k] for i in range(len(y))]))
            for k in range(1, 13)]
    print("2) 前 k 个候选里有正确答案的比例"
          "（朴素贝叶斯 1 到 3 字，按章划分的测试集）")
    print("   " + "  ".join(f"k={k} {topk[k - 1]:.1%}" for k in (1, 2, 3, 5)))
    out["topk"] = topk

    conf, right = P.max(1), order[:, 0] == y
    curve = []
    for t in np.round(np.arange(0, 0.95, 0.01), 2):
        keep = conf >= t
        if keep.sum() >= 10:
            curve.append([float(t), float(keep.mean()), float(right[keep].mean())])
    print("3) 只在置信度不低于阈值时自动分类，其余交给人（温度 T = %.1f）" % T)
    print("   阈值   自动分类的比例   这部分的准确率")
    for t, cov, a in curve:
        if t in (0.0, 0.3, 0.5, 0.7, 0.8):
            print(f"   {t:.1f}    {cov:>12.0%}   {a:>14.1%}")
    out["coverage"] = curve
    out["conf"] = [[round(float(c), 3), int(r)] for c, r in zip(conf, right)]

    labels = m.labels
    cm = np.zeros((12, 12), dtype=int)
    for t_, p_ in zip(y, order[:, 0]):
        cm[t_, p_] += 1
    pairs = sorted(((cm[i, j], labels[i], labels[j])
                    for i in range(12) for j in range(12) if i != j),
                   reverse=True)[:5]
    print("4) 最常见的五种混淆（真实 → 预测：段数）")
    for n, a, b in pairs:
        print(f"   {a} → {b}：{n}")
    per = {labels[i]: float(cm[i, i] / cm[i].sum()) for i in range(12)}
    worst = sorted(per.items(), key=lambda kv: kv[1])
    print("   各门课的准确率最低的三门："
          + "、".join(f"{c} {a:.0%}" for c, a in worst[:3]))
    print("   最高的两门：" + "、".join(f"{c} {a:.0%}" for c, a in worst[-2:]))
    out["labels"], out["cm"], out["per_course"] = labels, cm.tolist(), per

    print("5) 训练数据多一些有没有用（测试集不变）")
    rng = random.Random(0)
    shuffled = train[:]
    rng.shuffle(shuffled)
    fit_nb = nb(cfg["ngram"], cfg["alpha"])
    by_rows = []
    for frac in (0.25, 0.5, 0.75, 1.0):
        sub = shuffled[:int(len(train) * frac)]
        by_rows.append([frac, len(sub), acc(test, fit_nb(sub, test))])
    chapters = {}
    for r in train:
        chapters.setdefault(r["course"], []).append(r["chapter"])
    ranked = {c: sorted(set(chs), key=lambda ch: data.bucket(f"{c}#{ch}#lc", 0))
              for c, chs in chapters.items()}
    by_ch = []
    for k in (1, 2, 3, 4, 5):
        keep = {(c, ch) for c, chs in ranked.items() for ch in chs[:k]}
        sub = [r for r in train if (r["course"], r["chapter"]) in keep]
        by_ch.append([k, len(sub), acc(test, fit_nb(sub, test))])
    print("   章不变，随机只留一部分段落：")
    print("      " + "   ".join(f"{f:.0%} → {a:.1%}" for f, n, a in by_rows)
          + f"（全部 {len(train)} 段）")
    print("   每门课最多只用前几章（PyTorch 的课本来就只有 2 章训练数据）：")
    print("      " + "   ".join(f"{k} 章 {a:.1%}" for k, n, a in by_ch))
    out["by_rows"], out["by_ch"] = by_rows, by_ch
    out["temperature"] = T

    if len(sys.argv) > 1:
        with open(sys.argv[1], "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False)


if __name__ == "__main__":
    main()
