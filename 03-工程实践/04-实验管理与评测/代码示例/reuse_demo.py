"""测试集只能用一次：反复看着测试集改方案，会发生什么。
把 1 万张测试图片分成“公开”2000 张和“保留”8000 张，像比赛的排行榜：
每次改动都提交一次，只看得到公开部分的成绩；保留部分代表真正的新数据。
可用的改动：往集成里加一个模型，或者给某一类的分数加减一点偏置。
运行：python reuse_demo.py [结果.json]      （约 2 分钟）
"""
import json
import sys
import time

import numpy as np

import fmnist as fm

POOL = 30
SUBMITS = 300


def climb(probs, y, judge, rng):
    """爬山：随机提一个改动，在 judge（一组下标）上成绩变好就留下。
    方案 = 若干模型的概率取平均，再给每一类的对数概率加一个偏置。
    返回每次提交之后，当前方案在全部图片上的对错。"""
    total, n, bias = probs[0].copy(), 1, np.zeros(10)
    score = lambda t, k, b: (np.log(t / k) + b).argmax(1) == y
    cur = score(total, n, bias)
    hist = [cur]
    for _ in range(SUBMITS):
        t, k, b = total, n, bias.copy()
        if rng.random() < 0.5:
            t, k = total + probs[rng.integers(POOL)], n + 1
        else:
            b[rng.integers(10)] += rng.choice([-0.3, -0.1, 0.1, 0.3])
        new = score(t, k, b)
        if new[judge].mean() > cur[judge].mean():
            total, n, bias, cur = t, k, b, new
        hist.append(cur)
    return np.array(hist)


def main():
    t0 = time.time()
    data = fm.load()
    yv, yt = data[1][1].numpy(), data[2][1].numpy()
    runs = [fm.train(data, {"epochs": 3}, s, s) for s in range(POOL)]
    # 把验证集和测试集拼在一起，方便用同一套代码打分：前 1 万是验证，后 1 万是测试
    P = np.array([np.concatenate([r["prob_val"], r["prob_test"]]) for r in runs])
    y = np.concatenate([yv, yt])
    perm = np.random.default_rng(0).permutation(10000) + 10000
    pub, priv, val = perm[:2000], perm[2000:], np.arange(10000)
    out = {}

    print(f"1) {POOL} 个模型（同一配置、不同种子），挑公开部分成绩最好的那个")
    acc = [(P[i].argmax(1) == y) for i in range(POOL)]
    pa = np.array([a[pub].mean() for a in acc])
    qa = np.array([a[priv].mean() for a in acc])
    k = int(pa.argmax())
    print(f"   公开部分：它 {pa[k]:.2%}，{POOL} 个的平均 {pa.mean():.2%}，"
          f"高 {pa[k] - pa.mean():.2%}")
    print(f"   保留部分：它 {qa[k]:.2%}，{POOL} 个的平均 {qa.mean():.2%}，"
          f"高 {qa[k] - qa.mean():.2%}")

    print(f"\n2) 爬山 {SUBMITS} 次提交，每次留下让成绩变好的改动"
          "（重复 10 次取平均）")
    res = {"pub": [], "val": []}
    for rep in range(10):
        for judge_name, judge in [("pub", pub), ("val", val)]:
            h = climb(P, y, judge, np.random.default_rng(rep))
            res[judge_name].append([h[:, pub].mean(1), h[:, priv].mean(1),
                                    h[:, val].mean(1)])
    for judge_name, label in [("pub", "看着公开部分改"), ("val", "看着验证集改")]:
        r = np.array(res[judge_name])               # (10, 3, SUBMITS+1)
        d = (r[:, :, -1] - r[:, :, 0]).mean(0)
        print(f"   {label}：公开部分 {d[0]:+.2%}，保留部分 {d[1]:+.2%}，"
              f"验证集 {d[2]:+.2%}")
        rel = r - r[:, :, :1]
        out[judge_name] = rel.mean(0)[:, ::5].round(5).tolist()
    r = np.array(res["pub"])
    d = (r[:, :, -1] - r[:, :, 0]).mean(0)
    print(f"   看着公开部分改：公开部分的提升有 {(d[0] - d[1]) / d[0]:.0%} "
          f"在新数据上兑现不了")
    out["best_of"] = [float(v) for v in [pa[k], pa.mean(), qa[k], qa.mean()]]
    print(f"\n   用时 {time.time() - t0:.0f} 秒")
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False)


if __name__ == "__main__":
    main()
