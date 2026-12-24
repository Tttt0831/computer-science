"""第 2 章第 2、4 节：检查点里少存一样东西，续训会怎样。
先不中断地跑 1200 步作为对照；再跑到第 600 步存检查点、退出，
新开一个进程续训到 1200 步。检查点从“只存权重”开始，一样一样往里加，
比较续训后的训练损失、测试结果和最后的权重。
最后看一个检查点以外的因素：续训时换了线程数。"""
import json
import os
import subprocess
import sys
import tempfile

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
LEVELS = [("weights", "只存权重"), ("optim", "+ 优化器状态"),
          ("sched", "+ 学习率调度"), ("data", "+ 数据读到哪里"),
          ("rng", "+ 随机数状态")]


def run(args):
    cmd = [sys.executable, os.path.join(HERE, "train_job.py"), "--log", "10"] + args
    p = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return [json.loads(l) for l in p.stdout.splitlines()]


def pad(s, w):
    """按显示宽度补空格：一个汉字占两格。"""
    return s + " " * (w - sum(2 if ord(c) > 127 else 1 for c in s))


def curve(ev):
    return [[e["step"], e["loss"]] for e in ev if e["phase"] == "step"]


def max_diff(a, b):
    sa, sb = torch.load(a), torch.load(b)
    return max((sa[k] - sb[k]).abs().max().item() for k in sa)


def main():
    tmp = tempfile.mkdtemp()
    f = lambda name: os.path.join(tmp, name)
    out = {}
    print("1) 不中断地跑 1200 步")
    ev = run(["--out", f("ref.pt")])
    ref = ev[-1]
    print(f"   测试准确率 {ref['acc']:.2%}  测试损失 {ref['test_loss']:.4f}"
          f"  权重指纹 {ref['hash']}")
    out["ref"] = {"curve": curve(ev), "acc": ref["acc"], "loss": ref["test_loss"]}

    print("\n2) 跑到第 600 步存检查点、退出，再新开一个进程续训到第 1200 步")
    print("   检查点里有           大小     准确率   测试损失  和对照最大差  指纹")
    out["levels"] = []
    for key, name in LEVELS:
        ck = f(key + ".pt")
        first = run(["--stop", "600", "--ckpt", ck, "--keep", key])
        size = next(e["bytes"] for e in first if e["phase"] == "ckpt")
        ev = run(["--ckpt", ck, "--keep", key, "--resume",
                  "--out", f(key + "_end.pt")])
        d = ev[-1]
        diff = max_diff(f("ref.pt"), f(key + "_end.pt"))
        same = "相同" if d["hash"] == ref["hash"] else "不同"
        print(f"   {pad(name, 16)}{size / 1e6:6.2f} MB  {d['acc']:8.2%}  "
              f"{d['test_loss']:8.4f}  {diff:10.2e}    {same}")
        out["levels"].append({"key": key, "name": name, "bytes": size,
                              "acc": d["acc"], "loss": d["test_loss"], "diff": diff,
                              "same": d["hash"] == ref["hash"],
                              "curve": curve(first) + curve(ev)})
    print("\n3) 检查点什么都存了，但续训时把线程数从 4 改成 2")
    ck = f("rng.pt")
    run(["--stop", "600", "--ckpt", ck, "--keep", "rng"])
    ev = run(["--ckpt", ck, "--resume", "--threads", "2", "--out", f("t2.pt")])
    d = ev[-1]
    diff = max_diff(f("ref.pt"), f("t2.pt"))
    same = "相同" if d["hash"] == ref["hash"] else "不同"
    print(f"   测试准确率 {d['acc']:.2%}  测试损失 {d['test_loss']:.4f}"
          f"  权重和对照的最大差 {diff:.2e}  指纹{same}")
    out["threads"] = {"acc": d["acc"], "loss": d["test_loss"], "diff": diff,
                      "same": d["hash"] == ref["hash"], "curve": curve(ev)}
    if len(sys.argv) > 1:
        json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False)
    for name in os.listdir(tmp):
        os.remove(os.path.join(tmp, name))
    os.rmdir(tmp)


if __name__ == "__main__":
    main()
