"""把 config.json 里的模型训练好，导出成制品 artifacts/<指纹前 12 位>/。
1. 用交叉验证的预测拟合温度：朴素贝叶斯的原始概率太自信，要校准；
2. 用整个训练集训练，在测试集上评估，存盘；再读回来，核对预测逐段一样。
运行：python export.py"""
import os
import sys

import numpy as np

import train
from clf import artifact, config, data, model, runs


def softmax(z):
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def fit_temperature(scores, y):
    """找一个温度 T，让 softmax(分数 / T) 在验证集上的平均对数损失最小。"""
    S, y = np.array(scores), np.array(y)
    best = (np.inf, 1.0)
    for T in np.geomspace(1, 300, 241):
        p = softmax(S / T)[np.arange(len(y)), y]
        loss = float(np.mean(-np.log(p + 1e-300)))
        best = min(best, (loss, float(T)))
    return best[1]


def build(cfg, root, out_root):
    rows, digest = data.load(cfg["data"])
    train_rows, test = data.split(rows, cfg["split"], cfg["seed"],
                                  cfg["test_ratio"])
    scores, ys = [], []
    for tr, va in data.folds(train_rows, cfg["cv_folds"], cfg["seed"]):
        nb = model.NaiveBayes(cfg["ngram"], cfg["alpha"])
        nb.fit([r["text"] for r in tr], [r["course"] for r in tr])
        scores += [nb.scores(r["text"]) for r in va]
        ys += [nb.labels.index(r["course"]) for r in va]
    T = fit_temperature(scores, ys)
    nb = model.NaiveBayes(cfg["ngram"], cfg["alpha"], T)
    nb.fit([r["text"] for r in train_rows], [r["course"] for r in train_rows])
    S = np.array([nb.scores(r["text"]) for r in test])
    raw, cal = softmax(S).max(1), softmax(S / T).max(1)
    pred = [nb.labels[i] for i in S.argmax(1)]
    right = np.array([p == r["course"] for p, r in zip(pred, test)])
    stats = {"temperature": T, "test_acc": float(right.mean()),
             "conf_raw": float(raw.mean()), "conf": float(cal.mean()),
             "over99_raw": float((raw > 0.99).mean()),
             "over99": float((cal > 0.99).mean())}
    meta = {"data": digest, "code": runs.code_digest(root),
            "config": {k: v for k, v in cfg.items() if k != "data"},
            "metrics": {"test_acc": stats["test_acc"], "test_n": len(test)}}
    out = os.path.join(out_root, nb.fingerprint()[:12])
    artifact.save(nb, out, meta)
    loaded, man = artifact.load(out)       # 读回来的模型，预测必须逐段一样
    if any(loaded.predict(r["text"]) != p for r, p in zip(test, pred)):
        raise SystemExit("读回来的模型和刚训练好的模型预测不一样")
    return out, man, stats


def main():
    cfg = config.load(os.path.join(train.HERE, "config.json"), sys.argv)
    out, man, s = build(cfg, train.HERE, os.path.join(train.HERE, "artifacts"))
    size = sum(os.path.getsize(os.path.join(out, n)) for n in os.listdir(out))
    rel = os.path.relpath(out, train.HERE).replace(os.sep, "/")
    print(f"制品 {rel}，{len(os.listdir(out))} 个文件，{size / 1e6:.1f} MB")
    print(f"温度 T = {s['temperature']:.1f}（用交叉验证的预测拟合，没用测试集）")
    print(f"测试集准确率 {s['test_acc']:.1%}；"
          f"平均置信度：原始 {s['conf_raw']:.2f}，校准后 {s['conf']:.2f}")
    print(f"置信度超过 0.99 的预测：原始 {s['over99_raw']:.0%}，"
          f"校准后 {s['over99']:.0%}")


if __name__ == "__main__":
    main()
