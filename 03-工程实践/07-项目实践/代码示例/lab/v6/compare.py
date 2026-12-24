"""把 runs/ 里的记录列成表：交叉验证的按准确率排序，测试集的单独列在后面。
代码或数据和现在不同的记录标上 *：它们不是在同样的条件下跑的，不能直接比。
运行：python compare.py            前 10 名
      python compare.py --all      全部"""
import os
import sys

import train
from clf import config, data, runs


def main():
    cfg = config.load(os.path.join(train.HERE, "config.json"))
    now_code, now_data = runs.code_digest(train.HERE), data.load(cfg["data"])[1]
    recs = runs.all_runs(train.HERE)
    cv = [r for r in recs if r["eval"] == "cv"]
    cv.sort(key=lambda r: -r["metrics"]["acc"])
    test = [r for r in recs if r["eval"] == "test"]
    shown = cv if "--all" in sys.argv else cv[:10]
    print(f"共 {len(recs)} 条记录：交叉验证 {len(cv)} 条，测试集 {len(test)} 条")
    print("  记录        alpha  ngram         准确率   各折")
    for r in shown + test:
        if r is (test[0] if test else None):
            print("  ---- 测试集 ----")
        c, m = r["config"], r["metrics"]
        star = " " if (r["code"], r["data"]) == (now_code, now_data) else "*"
        folds = ""
        if len(m["folds"]) > 1:
            folds = "  ".join(f"{a:.1%}" for a in m["folds"])
        ngram = ",".join(map(str, c["ngram"]))
        alpha, acc = f"{c['alpha']:>5g}", f"{m['acc']:>8.1%}"
        print(f"{star} {r['id']}  {alpha}  {ngram:<10}  {acc}   {folds}".rstrip())


if __name__ == "__main__":
    main()
