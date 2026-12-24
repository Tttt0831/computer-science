"""一个假装在训练的程序：每步 0.05 秒，每 10 步打印一行日志，每 25 步存一次检查点（一个 JSON 文件）。
收到停止信号（Ctrl-C 的 SIGINT、kill 默认发的 SIGTERM，Windows 上还有 SIGBREAK）时，
不马上退出，而是做完这一步、存好检查点再走。再次运行时从检查点接着跑。
用法：python fake_train.py [检查点文件] [总步数]"""
import json
import signal
import sys
import time
from pathlib import Path

CKPT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("ckpt.json")
TOTAL = int(sys.argv[2]) if len(sys.argv) > 2 else 10000
stop = None


def on_signal(signum, frame):
    global stop
    stop = signal.Signals(signum).name          # 只记下来，在循环里安全的地方处理


for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
    if hasattr(signal, name):
        signal.signal(getattr(signal, name), on_signal)


def save(step):
    CKPT.write_text(json.dumps({"step": step}))


step = json.loads(CKPT.read_text())["step"] if CKPT.exists() else 0
print(f"从第 {step} 步开始", flush=True)
while step < TOTAL:
    time.sleep(0.05)                            # 假装在算一步
    step += 1
    if step % 10 == 0:
        print(f"第 {step} 步", flush=True)        # 日志：每 10 步一行
    if step % 25 == 0:
        save(step)
    if stop:
        save(step)
        print(f"收到 {stop}：做完第 {step} 步，存好检查点，退出", flush=True)
        sys.exit(0)
save(step)
print(f"训练完成：{step} 步", flush=True)
