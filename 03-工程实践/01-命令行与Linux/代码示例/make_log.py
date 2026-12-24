"""生成一份模拟的训练日志 train.log：3000 步，每 10 步一行 INFO，夹着一些 WARN 和 ERROR。
用固定的随机种子，每次生成的内容都一样。用法：python make_log.py [输出文件]"""
import math
import random
import sys
from datetime import datetime, timedelta

out = sys.argv[1] if len(sys.argv) > 1 else "train.log"
rng = random.Random(0)
t = datetime(2026, 12, 20, 10, 0, 0)
lines = []


def log(level, msg):
    lines.append(f"{t:%Y-%m-%d %H:%M:%S} {level} {msg}")


log("INFO", "start run=gpt-small seed=0 batch=64 lr=3.0e-04")
for step in range(10, 3001, 10):
    t += timedelta(seconds=rng.uniform(5.5, 6.5))
    loss = 1.2 + 3.4 * math.exp(-step / 700) + rng.gauss(0, 0.03)
    log("INFO", f"step={step} loss={loss:.4f} lr=3.0e-04")
    if rng.random() < 0.06:
        log("WARN", f"step={step} grad_norm={rng.uniform(5, 30):.1f} clipped")
    if step % 500 == 0:
        log("INFO", f"eval step={step} val_loss={loss + 0.05 + rng.gauss(0, 0.02):.4f}")
    if step in (1270, 2410):
        log("ERROR", f"dataloader worker {rng.randrange(8)} exited unexpectedly, restarted")
    if step == 1880:
        log("ERROR", "checkpoint write failed: No space left on device")
log("INFO", "done")
with open(out, "w", encoding="utf-8", newline="\n") as f:
    f.write("\n".join(lines) + "\n")
print(f"写入 {out}：{len(lines)} 行")
