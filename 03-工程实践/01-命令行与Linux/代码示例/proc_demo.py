"""课程 01 第 2 章：进程、信号、环境变量与工作目录、GPU 显存。
1) 进程：子进程有自己的编号和内存，结束时把退出码交给父进程；
2) 信号：让 fake_train.py 优雅地停下（它会存好检查点）和强行结束它（来不及存），各丢了多少步；
3) 环境变量与工作目录：子进程继承父进程的环境，改了也传不回去；CUDA_VISIBLE_DEVICES 决定看得见几块 GPU；
4) 看资源：分配 1 GiB 显存前后，nvidia-smi 和 PyTorch 各看到多少。
python proc_demo.py [--json data.json]"""
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable
ENV = dict(os.environ, PYTHONUTF8="1")
WIN = sys.platform == "win32"
J = {}


def run(code, exe=PY, **kw):
    """在子进程里运行一段 Python，返回 (标准输出, 退出码)。"""
    r = subprocess.run([exe, "-c", code], capture_output=True, text=True, encoding="utf-8",
                       env=kw.pop("env", ENV), **kw)
    return r.stdout.strip(), r.returncode


print("1) 进程")
# Windows 的虚拟环境里 python.exe 只是个启动器，会再启动真正的解释器，进程树里多一层。
# 这一部分直接用真正的解释器（sys._base_executable），父子关系更清楚。
BASE = getattr(sys, "_base_executable", PY)
print(f"父进程 pid={os.getpid()}")
out, rc = run("import os, sys; x = 1; x += 41; print(f'子进程 pid={os.getpid()} ppid={os.getppid()} x={x}'); "
              "sys.exit(3)", exe=BASE)
print(out)
print(f"父进程看到子进程的退出码：{rc}")
x = 1
print(f"父进程里的 x 仍然是 {x}：子进程改的是自己那一份内存")

print()
print("2) 信号：优雅停止与强行结束")


def start_train(ckpt):
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if WIN else 0
    p = subprocess.Popen([PY, str(HERE / "fake_train.py"), str(ckpt)], stdout=subprocess.PIPE,
                         text=True, encoding="utf-8", env=ENV, creationflags=flags)
    lines = []
    th = threading.Thread(target=lambda: lines.extend(iter(p.stdout.readline, "")), daemon=True)
    th.start()
    return p, lines, th


with tempfile.TemporaryDirectory() as tmp:
    for mode in ("优雅停止", "强行结束"):
        ck = Path(tmp) / f"{mode}.json"
        p, lines, th = start_train(ck)
        time.sleep(2.4)
        seen = int(lines[-1].split()[1]) if lines and lines[-1].startswith("第") else 0
        t0 = time.perf_counter()
        if mode == "优雅停止":
            sig = "CTRL_BREAK_EVENT（Windows 上的 SIGTERM）" if WIN else "SIGTERM"
            p.send_signal(signal.CTRL_BREAK_EVENT if WIN else signal.SIGTERM)
        else:
            sig = "TerminateProcess（Windows 上的 SIGKILL）" if WIN else "SIGKILL"
            p.kill()
        rc = p.wait()
        th.join(1)
        dt = (time.perf_counter() - t0) * 1000
        saved = json.loads(ck.read_text())["step"] if ck.exists() else 0
        last = lines[-1].strip() if lines else ""
        print(f"[{mode}] 第 {seen} 步之后发送 {sig}")
        print(f"    程序的最后一行输出：{last}")
        print(f"    {dt:.0f} ms 后结束，退出码 {rc}；检查点在第 {saved} 步")
        J[mode] = {"saved": saved, "seen": seen, "rc": rc, "last": last}
    print("重新运行时，优雅停止的那次从第 {} 步接着跑，强行结束的那次从第 {} 步。".format(
        J["优雅停止"]["saved"], J["强行结束"]["saved"]))

print()
print("3) 环境变量与工作目录")
out, _ = run("import os; print('子进程看到 LR =', os.environ.get('LR'))", env=dict(ENV, LR="0.1"))
print(out)
run("import os; os.environ['LR'] = '999'", env=dict(ENV, LR="0.1"))
print("子进程把 LR 改成 999 之后，父进程的 LR =", os.environ.get("LR"))
code = "import torch; print(torch.cuda.is_available(), torch.cuda.device_count())"
for v in (None, "0", ""):
    env = dict(ENV)
    env.pop("CUDA_VISIBLE_DEVICES", None)
    if v is not None:
        env["CUDA_VISIBLE_DEVICES"] = v
    out, _ = run(code, env=env)
    name = "不设置" if v is None else f'CUDA_VISIBLE_DEVICES="{v}"'
    pad = 26 - len(name) - (3 if v is None else 0)           # 一个汉字占两格
    print(f"{name}{' ' * pad} → cuda 可用、GPU 数量：{out}")
with tempfile.TemporaryDirectory() as tmp:
    code = "from pathlib import Path; print(Path('fake_train.py').exists())"
    a, _ = run(code, cwd=HERE)
    b, _ = run(code, cwd=tmp)
    c, _ = run(f"from pathlib import Path; print((Path(r'{HERE}') / 'fake_train.py').exists())", cwd=tmp)
    print(f"相对路径 fake_train.py：在代码目录里运行 {a}，在别的目录里运行 {b}")
    print(f"用脚本自己的位置拼出路径：在别的目录里运行也是 {c}")

print()
print("4) 看资源：GPU 显存")
gpu = {}
q = ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"]
smi = lambda: [int(x) for x in subprocess.run(q, capture_output=True, text=True).stdout.split(",")]
try:
    import torch
    print("CPU 逻辑核数：", os.cpu_count())
    u0 = smi()
    print(f"开始：nvidia-smi 显示已用 {u0[0]} MiB / {u0[1]} MiB，利用率 {u0[2]}%")
    x = torch.empty(1024 ** 3 // 4, device="cuda")          # 2.7 亿个 FP32 = 1 GiB
    torch.cuda.synchronize()
    time.sleep(0.5)
    u1 = smi()
    alloc = torch.cuda.memory_allocated() / 2 ** 20
    print(f"分配 1 GiB 张量后：nvidia-smi {u1[0]} MiB；PyTorch 分配了 {alloc:.0f} MiB")
    del x
    u2 = smi()
    res = torch.cuda.memory_reserved() / 2 ** 20
    print(f"del 之后：nvidia-smi {u2[0]} MiB；PyTorch 分配 {torch.cuda.memory_allocated() / 2**20:.0f} MiB，"
          f"缓存着 {res:.0f} MiB")
    torch.cuda.empty_cache()
    time.sleep(0.5)
    u3 = smi()
    print(f"empty_cache 之后：nvidia-smi {u3[0]} MiB（剩下的是 CUDA 上下文）")
    a = torch.randn(4096, 4096, device="cuda")
    t = time.time()
    while time.time() - t < 1.5:
        a = a @ a
        a = a / a.norm()
    u4 = smi()
    print(f"连续做矩阵乘法时：nvidia-smi {u4[0]} MiB，利用率 {u4[2]}%")
    gpu = {"start": u0[0], "alloc": u1[0], "del": u2[0], "empty": u3[0], "busy": u4[0], "util": u4[2],
           "total": u0[1], "torch_alloc": round(alloc), "reserved": round(res)}
except Exception as e:                                     # 没有 GPU 或没有 nvidia-smi
    print("跳过：", type(e).__name__, e)
J["gpu"] = gpu

if "--json" in sys.argv:
    Path(sys.argv[sys.argv.index("--json") + 1]).write_text(json.dumps(J, ensure_ascii=False, indent=1),
                                                            encoding="utf-8")
