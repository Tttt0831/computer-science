"""读 config.json，用命令行的 --set key=value 覆盖。键名、类型、取值都检查。"""
import json
import os
import sys

CHOICES = {"split": {"random", "chapter"}}


def load(path, argv=()):
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    sets = []
    if "--set" in argv:                     # --set 后面到下一个 -- 开头的参数为止
        for item in argv[argv.index("--set") + 1:]:
            if item.startswith("--"):
                break
            sets.append(item)
    for item in sets:
        key, _, text = item.partition("=")
        if key not in cfg:
            raise SystemExit(f"没有这个参数：{key}（可以用的有 {', '.join(cfg)}）")
        value = json.loads(text) if text[:1] in "[0123456789-" else text
        if type(value) is not type(cfg[key]) and not (
                isinstance(value, int) and isinstance(cfg[key], float)):
            want = type(cfg[key]).__name__
            raise SystemExit(f"{key} 应该是 {want}，给的是 {text}")
        cfg[key] = value
    for key, ok in CHOICES.items():
        if cfg[key] not in ok:
            allowed = " 或 ".join(sorted(ok))
            raise SystemExit(f"{key} 只能是 {allowed}，给的是 {cfg[key]}")
    cfg["data"] = os.path.normpath(os.path.join(os.path.dirname(path), cfg["data"]))
    return cfg
