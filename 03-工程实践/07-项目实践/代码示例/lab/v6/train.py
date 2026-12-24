"""课程段落分类器 v6：训练和评估同 v4，导出和服务同 v5；新增监控和持续集成。
运行：python train.py                  在训练集内部按章做交叉验证
      python train.py --final          用整个训练集训练，在测试集上评估
      python train.py --set alpha=0.3  临时改参数（--set 放在最后）
      python sweep.py                  一批参数一起跑
      python compare.py                把 runs/ 里的记录列成表
      python export.py                 导出制品 artifacts/<编号>/
      python serve.py artifacts/<编号>  开服务，默认端口 8401
      python smoke.py artifacts/<编号>  冒烟测试
      python traffic.py artifacts/<编号>  模拟上线后的流量，日志写到 logs/
      python monitor.py logs/requests.jsonl artifacts/<编号>   看日志报警
      python ci.py                     从测试到发布跑一遍，发布到 releases/
配置、数据、代码和评估方式都和以前某次一样，就直接读那次的记录，不再重跑。"""
import os
import sys
import time

from clf import config, data, model, runs

HERE = os.path.dirname(os.path.abspath(__file__))


def fit_predict(cfg, train, test):
    nb = model.NaiveBayes(cfg["ngram"], cfg["alpha"])
    nb.fit([r["text"] for r in train], [r["course"] for r in train])
    return [nb.predict(r["text"]) for r in test]


def accuracy(rows, preds):
    return sum(p == r["course"] for r, p in zip(rows, preds)) / len(rows)


def run(cfg, final=False):
    """跑一次（或者读出以前那次）。返回 (记录, 是否读的旧记录)。"""
    rows, digest = data.load(cfg["data"])
    spec = {"config": {k: v for k, v in cfg.items() if k != "data"}, "data": digest,
            "code": runs.code_digest(HERE), "eval": "test" if final else "cv"}
    rid = runs.run_id(spec)
    old = runs.load(HERE, rid)
    if old:
        return old, True
    t0 = time.perf_counter()
    train, test = data.split(rows, cfg["split"], cfg["seed"], cfg["test_ratio"])
    if final:
        pairs = [(test, fit_predict(cfg, train, test))]
    else:
        pairs = [(va, fit_predict(cfg, tr, va))
                 for tr, va in data.folds(train, cfg["cv_folds"], cfg["seed"])]
    accs = [accuracy(r, p) for r, p in pairs]
    metrics = {"acc": sum(accs) / len(accs), "folds": accs}
    preds = [(r["id"], r["course"], p) for rs, ps in pairs for r, p in zip(rs, ps)]
    rec = runs.save(HERE, rid, spec, metrics, preds, time.perf_counter() - t0)
    return rec, False


def main():
    cfg = config.load(os.path.join(HERE, "config.json"), sys.argv)
    rec, cached = run(cfg, final="--final" in sys.argv)
    m = rec["metrics"]
    what = "测试集" if rec["eval"] == "test" else f"{len(m['folds'])} 折交叉验证"
    folds = ""
    if len(m["folds"]) > 1:
        folds = "（各折 " + "、".join(f"{a:.1%}" for a in m["folds"]) + "）"
    print(f"记录 runs/{rec['id']}{'（已经跑过，直接读记录）' if cached else ''}")
    c = rec["config"]
    print(f"数据 {rec['data'][:12]}，代码 {rec['code'][:12]}，"
          f"ngram {c['ngram']}，alpha {c['alpha']}")
    print(f"{what}准确率 {m['acc']:.1%}{folds}")


if __name__ == "__main__":
    main()
