"""一个假装在训练的命令行程序，演示参数、帮助信息和配置的优先级。
同一个设置可以来自四个地方，后面的覆盖前面的：
    默认值 < 配置文件（--config） < 环境变量（TRAIN_LR 这样的名字） < 命令行参数
用法：python train_cli.py --help"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

DEFAULTS = {"lr": 0.001, "epochs": 3, "batch_size": 64, "out": "runs/default"}
TYPES = {"lr": float, "epochs": int, "batch_size": int, "out": str}


def build_parser():
    p = argparse.ArgumentParser(
        prog="train_cli.py",
        description="训练一个（假的）模型，把指标写进 输出目录/metrics.json。",
        epilog="例子：python train_cli.py --lr 0.01 --epochs 5 --out runs/exp1")
    p.add_argument("--config", metavar="FILE", help="JSON 配置文件")
    p.add_argument("--lr", type=float, help=f"学习率，默认 {DEFAULTS['lr']}")
    p.add_argument("--epochs", type=int, help=f"训练轮数，默认 {DEFAULTS['epochs']}")
    p.add_argument("--batch-size", type=int, metavar="N",
                   help=f"批大小，默认 {DEFAULTS['batch_size']}")
    p.add_argument("--out", metavar="DIR", help=f"输出目录，默认 {DEFAULTS['out']}")
    p.add_argument("--dry-run", action="store_true", help="只打印最终配置，不训练")
    p.add_argument("--fail-at", type=int, metavar="EPOCH", help="（演示用）在这一轮出错")
    return p


def resolve(args):
    """按优先级合并四个来源，同时记下每个值来自哪里。"""
    cfg = {k: (v, "默认值") for k, v in DEFAULTS.items()}
    if args.config:
        for k, v in json.loads(Path(args.config).read_text(encoding="utf-8")).items():
            cfg[k] = (TYPES[k](v), "配置文件")
    for k in DEFAULTS:
        env = os.environ.get("TRAIN_" + k.upper())
        if env is not None:
            cfg[k] = (TYPES[k](env), "环境变量")
    for k in DEFAULTS:
        v = getattr(args, k)
        if v is not None:
            cfg[k] = (v, "命令行")
    return cfg


def save_atomic(path, text):
    """先写临时文件，再一步换上去：读到的要么是旧文件，要么是完整的新文件（见第 4 节）。"""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def main(argv=None):
    args = build_parser().parse_args(argv)
    cfg = resolve(args)
    if cfg["lr"][0] <= 0:                                     # 类型对了，值也要检查
        sys.exit(f"train_cli.py: 错误：学习率必须大于 0，收到 {cfg['lr'][0]}")
    for k, (v, src) in cfg.items():
        print(f"  {k:<10} = {v!s:<14} ← {src}")
    if args.dry_run:
        return
    c = {k: v for k, (v, _) in cfg.items()}
    out = Path(c["out"])
    out.mkdir(parents=True, exist_ok=True)
    for ep in range(1, c["epochs"] + 1):
        if ep == args.fail_at:
            sys.exit(f"错误：第 {ep} 轮出现 NaN，停止训练")
        loss = 2.3 * math.exp(-ep * c["lr"] * 30) + 0.3      # 一条假的损失曲线
        print(f"epoch {ep}/{c['epochs']}  loss {loss:.3f}", flush=True)
        save_atomic(out / "metrics.json", json.dumps({"epoch": ep, "loss": round(loss, 4)}))
    print(f"完成，指标写在 {(out / 'metrics.json').as_posix()}")


if __name__ == "__main__":
    main()
