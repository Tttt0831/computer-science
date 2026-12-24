"""阶段 03 第 3 章：一个最小的实验记录器。
每次运行建一个目录，存下：配置、运行环境、每个 epoch 的指标、最终结果。
最后从磁盘读回所有运行，做成一张对比表。不依赖任何第三方工具。"""
import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torchvision import datasets

RUNS = Path(__file__).resolve().parent / "runs"
ROOT = Path(__file__).resolve().parents[2] / "data"
device = "cuda" if torch.cuda.is_available() else "cpu"


class Run:
    def __init__(self, name, config):
        self.dir = RUNS / f"{datetime.now():%Y%m%d-%H%M%S}-{name}"
        self.dir.mkdir(parents=True)
        self._write("config.json", config)
        self._write("env.json", {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "command": " ".join([Path(sys.executable).name] + sys.argv),
            "start": datetime.now().isoformat(timespec="seconds"),
        })
        self.metrics = open(self.dir / "metrics.jsonl", "w", encoding="utf-8")

    def _write(self, fname, obj):
        (self.dir / fname).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")

    def log(self, **values):                     # 一行一个 JSON：追加写入，中断了也不丢前面的记录
        self.metrics.write(json.dumps(values, separators=(",", ":")) + "\n")
        self.metrics.flush()

    def finish(self, **summary):
        self.metrics.close()
        self._write("summary.json", summary)


ds = datasets.FashionMNIST(ROOT, train=True, download=True)
X = ds.data.float().div(255).sub(0.286).div(0.353).flatten(1).to(device)
Y = ds.targets.to(device)
perm = torch.randperm(len(X), generator=torch.Generator().manual_seed(0)).to(device)
val_idx, train_idx = perm[:5000], perm[5000:]


def train(cfg, run):
    torch.manual_seed(cfg["seed"])
    model = nn.Sequential(nn.Linear(784, cfg["hidden"]), nn.ReLU(), nn.Linear(cfg["hidden"], 10)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    best = 0.0
    for epoch in range(1, cfg["epochs"] + 1):
        t0 = time.time()
        model.train()
        order = train_idx[torch.randperm(len(train_idx), device=device)]
        total = 0.0
        for k in range(0, len(order), cfg["batch_size"]):
            b = order[k:k + cfg["batch_size"]]
            loss = F.cross_entropy(model(X[b]), Y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        model.eval()
        with torch.no_grad():
            out = model(X[val_idx])
            vl = F.cross_entropy(out, Y[val_idx]).item()
            va = (out.argmax(1) == Y[val_idx]).float().mean().item()
        best = max(best, va)
        run.log(epoch=epoch, train_loss=round(total / len(order), 4), val_loss=round(vl, 4),
                val_acc=round(va, 4), seconds=round(time.time() - t0, 2))
    run.finish(best_val_acc=round(best, 4), final_val_acc=round(va, 4))


if __name__ == "__main__":
    base = {"seed": 0, "hidden": 256, "lr": 1e-3, "batch_size": 128, "epochs": 5}
    for lr in [3e-4, 1e-3, 3e-3]:
        cfg = dict(base, lr=lr)
        train(cfg, Run(f"lr{lr:g}", cfg))
        time.sleep(1)                                  # 让目录名的时间戳不同

    print("runs/ 目录下的一次运行：")
    last = sorted(RUNS.iterdir())[-1]
    for f in sorted(last.iterdir()):
        print(f"  {last.name}/{f.name:14s} {f.stat().st_size:5d} 字节")
    print("\nmetrics.jsonl 的前两行：")
    for line in (last / "metrics.jsonl").read_text(encoding="utf-8").splitlines()[:2]:
        print(" ", line)

    print("\n所有运行（按最好验证准确率排序）：")
    rows = []
    for d in sorted(RUNS.iterdir()):
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        s = json.loads((d / "summary.json").read_text(encoding="utf-8"))
        rows.append((s["best_val_acc"], d.name, cfg["lr"], s["final_val_acc"]))
    print(f"  {'运行':26s} {'lr':>7s} {'最好':>7s} {'最终':>7s}")
    for best, name, lr, final in sorted(rows, reverse=True):
        print(f"  {name:26s} {lr:7g} {best:7.4f} {final:7.4f}")
