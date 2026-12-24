"""课程段落分类器 v3：模型换成 NumPy 版本，加上测试。
运行：python train.py
      python -m unittest          跑 tests/ 里的全部测试（在这个目录下运行）"""
import os
import sys
import time

from clf import config, data, model

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    t0 = time.perf_counter()
    cfg = config.load(os.path.join(HERE, "config.json"), sys.argv)
    rows, digest = data.load(cfg["data"])
    train, test = data.split(rows, cfg["split"], cfg["seed"], cfg["test_ratio"])
    nb = model.NaiveBayes(cfg["ngram"], cfg["alpha"])
    nb.fit([r["text"] for r in train], [r["course"] for r in train])
    right = sum(nb.predict(r["text"]) == r["course"] for r in test)
    print(f"数据 {digest[:12]}，{len(rows)} 段；划分方式 {cfg['split']}")
    print(f"训练集 {len(train)} 段，测试集 {len(test)} 段，"
          f"准确率 {right / len(test):.1%}")
    print(f"模型指纹 {nb.fingerprint()[:12]}（{time.perf_counter() - t0:.1f} 秒）")


if __name__ == "__main__":
    main()
