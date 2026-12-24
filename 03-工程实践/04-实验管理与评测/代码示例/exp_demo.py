"""实验记录：一次运行留下什么、配置怎样合并、一组实验怎样比较、怎样复现。
所有运行都写进一个临时目录，演示结束就删掉。
运行：python exp_demo.py [结果.json]
"""
import json
import os
import sys
import tempfile

import common as cm
import config
import exp
import tracker

CODE = [os.path.join(cm.HERE, f) for f in ["exp.py", "common.py", "metrics.py"]] + \
    [os.path.join(cm.DE, "textclf.py")]
DATA = [os.path.join(cm.DE, "data", "paragraphs-clean.jsonl")]


def execute(root, cfg, rows, courses, y, data=DATA):
    run = tracker.Run(root, cfg, CODE, data)
    if run.done():
        return run, False
    run.start()
    summary, pred = exp.run(cfg, rows, courses, y, log=run.log)
    run.finish(preds=pred.tolist(), **summary)
    return run, True


def short(cfg):
    f = tracker.flatten(cfg)
    return (f"alpha={f['model.alpha']:<5} ngram={str(f['features.ngram']):<10}"
            f"words={str(f['features.words']).lower():<6}")


def main():
    rows, courses, y = cm.load()
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        root = os.path.join(tmp, "runs")

        print("1) 一次运行留下了什么（默认配置）")
        cfg, _ = config.load()
        run, _ = execute(root, cfg, rows, courses, y)
        files = {}
        for name in sorted(os.listdir(run.dir)):
            path = os.path.join(run.dir, name)
            print(f"   runs/{run.id}/{name:<14}{os.path.getsize(path):>7} 字节")
            with open(path, encoding="utf-8") as f:
                files[name] = f.read()
        meta = json.loads(files["meta.json"])
        print("   meta.json 记下的代码哈希：")
        print("     " + "，".join(f"{k} {v[:8]}" for k, v in meta["code"].items()))
        print(f"   数据哈希：{list(meta['data'].values())[0][:8]}；"
              f"Python {meta['python']}，numpy {meta['numpy']}")
        print("   metrics.jsonl 的前两行：")
        for line in files["metrics.jsonl"].splitlines()[:2]:
            print("     " + line)
        s = json.loads(files["summary.json"])
        print(f"   summary.json：准确率 {s['acc']:.2%}，"
              f"宏平均 F1 {s['macro_f1']:.2%}")
        files["preds.json"] = files["preds.json"][:120] + " …"
        out["files"], out["first_id"] = files, run.id

        print("\n2) 配置：默认值 → 配置文件 → 命令行")
        path = os.path.join(tmp, "trigram.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"features": {"ngram": [1, 2, 3]},
                       "model": {"alpha": 0.03}}, f)
        print('   trigram.json：{"features": {"ngram": [1, 2, 3]}, '
              '"model": {"alpha": 0.03}}')
        ov = ["model.alpha=0.01", "features.words=true"]
        print("   命令行：" + "  ".join(ov))
        cfg, src = config.load(path, ov)
        flat = tracker.flatten(cfg)
        for k in flat:
            print(f"     {k:<18}= {json.dumps(flat[k]):<12}（{src[k]}）")
        out["resolved"] = [[k, json.dumps(flat[k]), src[k]] for k in flat]
        out["errors"] = []
        for bad in ["mdoel.alpha=0.1", "model.alpha=abc", "eval.folds=1",
                    "features.ngram=[1,5]"]:
            try:
                config.load(overrides=[bad])
            except config.ConfigError as e:
                print(f"   {bad}")
                print(f"     → {e}")
                out["errors"].append([bad, str(e)])

        print("\n3) 一组实验：alpha 4 个值 × n-gram 2 种 × 是否加英文单词 2 种")
        grid = [[f"model.alpha={a}", f"features.ngram={ng}", f"features.words={w}"]
                for a in [0.01, 0.03, 0.1, 0.3] for ng in ["[1,2]", "[1,2,3]"]
                for w in ["false", "true"]]
        ran = sum(execute(root, config.load(overrides=o)[0], rows, courses, y)[1]
                  for o in grid)
        print(f"   第一遍：{len(grid)} 组配置，实际运行 {ran} 次"
              f"（默认配置第 1 部分已经跑过）")
        ran = sum(execute(root, config.load(overrides=o)[0], rows, courses, y)[1]
                  for o in grid)
        print(f"   再跑一遍：实际运行 {ran} 次，其余按编号认出是跑过的，直接跳过")
        runs = sorted(tracker.load_runs(root), key=lambda r: -r["summary"]["acc"])
        print("   排名  编号      配置" + " " * 35 + "准确率  宏平均F1")
        for i, r in enumerate(runs):
            if i < 5 or i == len(runs) - 1 or r["id"] == out["first_id"]:
                acc, f1 = r["summary"]["acc"], r["summary"]["macro_f1"]
                print(f"   {i + 1:>3}   {r['id']}  {short(r['config'])}"
                      f"{acc:6.2%}  {f1:6.2%}")
        out["runs"] = [{"id": r["id"], "cfg": tracker.flatten(r["config"]),
                        "acc": r["summary"]["acc"], "f1": r["summary"]["macro_f1"],
                        "per": r["summary"]["f1"]} for r in runs]

        print("\n4) 比较两次运行：默认配置 和 排第一的")
        a = next(r for r in runs if r["id"] == out["first_id"])
        b = runs[0]
        d = tracker.diff(a, b)
        for part, k, va, vb in d:
            if part != "summary" or k in ["acc", "macro_f1"]:
                print(f"   {part:<8}{k:<16}{json.dumps(va):>8} → {json.dumps(vb)}")
        f1 = sorted([(vb - va, k[3:]) for part, k, va, vb in d
                     if k.startswith("f1.")], reverse=True)
        print("   各门课 F1 提升最多的：" +
              "，".join(f"{c} {v:+.1%}" for v, c in f1[:2]))
        print("   各门课 F1 提升最少的：" +
              "，".join(f"{c} {v:+.1%}" for v, c in f1[-2:]))

        print("\n5) 复现排第一的运行：只凭它目录里的 config.json")
        rdir = os.path.join(root, b["id"])
        with open(os.path.join(rdir, "config.json"), encoding="utf-8") as f:
            saved = json.load(f)
        with open(os.path.join(rdir, "preds.json"), encoding="utf-8") as f:
            old = json.load(f)
        s, pred = exp.run(saved, rows, courses, y)
        same = sum(int(p == q) for p, q in zip(pred.tolist(), old))
        print(f"   重新运行：准确率 {s['acc']:.2%}，"
              f"2593 个预测里 {same} 个和原来相同")
        rec = b["meta"]["data"]["paragraphs-clean.jsonl"]
        now = tracker.file_hash(DATA[0])
        print(f"   数据哈希：记录的 {rec[:8]}，现在的 {now[:8]}")
        changed = os.path.join(tmp, "paragraphs-clean.jsonl")
        with open(DATA[0], encoding="utf-8") as f:
            lines = f.readlines()
        with open(changed, "w", encoding="utf-8", newline="\n") as f:
            f.writelines(lines[:-1])
        r2 = tracker.Run(root, saved, CODE, [changed])
        print(f"   如果数据少了最后一行：数据哈希变成 "
              f"{r2.meta['data']['paragraphs-clean.jsonl'][:8]}，")
        print(f"   编号从 {b['id']} 变成 {r2.id}，不会被误认为跑过")
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False)


if __name__ == "__main__":
    main()
