"""第 1 章第 1 节：一个训练作业的一生。
真的启动 train_job.py 子进程，记下每个阶段的时刻。
1) 正常跑完：每个阶段用了多久
2) 中途被杀掉，从最近的检查点重启：丢了多少工作，多花了多少时间
3) 有效训练时间占比：作业越短，固定开销占的比例越大
在空闲的机器上运行，计时才准。"""
import json
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def pad(s, w):
    """按显示宽度补空格：汉字占两格。"""
    return s + " " * (w - sum(2 if ord(c) > 0x2E80 else 1 for c in s))
STEPS, EVERY = 1200, 300


def launch(args, kill_at=None):
    """启动一个作业，逐行读它打印的阶段，记下父进程收到每一行的时刻（相对启动）。"""
    t0 = time.time()
    cmd = [sys.executable, os.path.join(HERE, "train_job.py")] + args
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, bufsize=1)
    events = []
    for line in p.stdout:
        e = json.loads(line)
        e["recv"] = time.time() - t0
        events.append(e)
        if kill_at and e["phase"] == "step" and e["step"] >= kill_at:
            p.kill()                          # 模拟机器故障：进程直接消失
            break
    p.wait()
    return events, time.time() - t0


def phases(events, total):
    """把事件变成各阶段的时长。子进程第一行的 t 是它自己的计时，
    和父进程收到这一行的时刻相减，就是解释器启动的时间。"""
    get = lambda ph: next(e for e in events if e["phase"] == ph)
    start = get("import")["recv"] - get("import")["t"]
    ck = sum(e["secs"] for e in events if e["phase"] == "ckpt")
    last = [e for e in events if e["phase"] == "step"][-1]["recv"]  # 最后一步
    first, done = get("first_step")["recv"], get("done")["recv"]
    return [("启动 Python 解释器", start),
            ("导入 PyTorch 等库", get("import")["recv"] - start),
            ("读入数据", get("data")["recv"] - get("import")["recv"]),
            ("建模型和优化器", get("model")["recv"] - get("data")["recv"]),
            ("第一步训练", first - get("model")["recv"]),
            ("其余的训练", last - first - ck),
            ("存检查点", ck),
            ("在测试集上评估", done - last),
            ("进程退出", total - done)]


def main():
    out = {}
    tmp = tempfile.mkdtemp()
    ckpt = os.path.join(tmp, "job.pt")

    print(f"1) 正常跑完：{STEPS} 步，每 {EVERY} 步存一次检查点")
    args = ["--steps", str(STEPS), "--every", str(EVERY), "--ckpt", ckpt,
            "--log", "50"]
    ev, total = launch(args)
    ph = phases(ev, total)
    for name, secs in ph:
        print(f"   {pad(name, 20)}{secs:7.2f} 秒  {secs / total:6.1%}")
    train = ph[4][1] + ph[5][1]
    per_step = ph[5][1] / (STEPS - 1)
    fixed = total - train - ph[6][1]                 # 训练、存盘以外的全部
    done = ev[-1]
    print(f"   合计 {total:.2f} 秒；每步 {per_step * 1000:.1f} 毫秒；"
          f"固定开销 {fixed:.2f} 秒")
    print(f"   测试准确率 {done['acc']:.2%}，权重指纹 {done['hash']}")
    out["normal"] = {"phases": ph, "total": total, "events": ev,
                     "per_step": per_step}

    print(f"\n2) 跑到第 1050 步时进程被杀掉，然后从检查点重启")
    os.remove(ckpt)
    ev1, t1 = launch(args, kill_at=1050)
    last = max(e["step"] for e in ev1 if e["phase"] == "ckpt")
    ran = max(e["step"] for e in ev1 if e["phase"] == "step")
    ev2, t2 = launch(args + ["--resume"])
    restore = next(e for e in ev2 if e["phase"] == "restore")
    d2 = ev2[-1]
    print(f"   第一次：跑到第 {ran} 步被杀，最近的检查点在第 {last} 步，"
          f"{ran - last} 步白跑了")
    print(f"   第二次：从第 {restore['step']} 步接着跑，"
          f"恢复检查点之前花了 {restore['recv']:.2f} 秒")
    print(f"   两次合计 {t1 + t2:.2f} 秒，比不中断多 {t1 + t2 - total:.2f} 秒")
    same = "完全相同" if d2["hash"] == done["hash"] else "不同"
    print(f"   最后的权重指纹 {d2['hash']}，和不中断的{same}")
    out["killed"] = {"events1": ev1, "t1": t1, "events2": ev2, "t2": t2,
                     "last": last, "ran": ran, "same": d2["hash"] == done["hash"]}

    print("\n3) 有效训练时间占比 = 训练 /（训练 + 固定开销 + 存检查点）")
    ck_cost = ph[6][1] / (STEPS // EVERY)
    rows = []
    for label, steps in [("1 分钟", 60 / per_step), ("10 分钟", 600 / per_step),
                         ("1 小时", 3600 / per_step), ("1 天", 86400 / per_step)]:
        tr = steps * per_step
        for f_label, f in [(f"这台机器（{fixed:.1f} 秒）", fixed),
                           ("真实集群（假设 10 分钟）", 600)]:
            g = tr / (tr + f + steps / EVERY * ck_cost)
            rows.append([label, f_label, g])
            print(f"   训练 {pad(label, 8)}固定开销按{pad(f_label, 26)}"
                  f"有效占比 {g:6.1%}")
    out["goodput"] = rows
    if len(sys.argv) > 1:
        json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False)
    for f in os.listdir(tmp):
        os.remove(os.path.join(tmp, f))
    os.rmdir(tmp)


if __name__ == "__main__":
    main()
