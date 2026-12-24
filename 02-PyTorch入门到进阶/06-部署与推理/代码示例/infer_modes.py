"""阶段 06 第 1 章：推理和训练有什么不同。
1) train() 和 eval()：BatchNorm 在两种模式下算的东西不一样；
2) 推理不需要梯度：no_grad / inference_mode 省下多少显存和时间；
3) 批次大小：一次处理 1 张图和一次处理 256 张图，延迟和吞吐各是多少。
python infer_modes.py                   # 打印结果
python infer_modes.py --json data.json  # 同时把网页可视化用的数据存进文件"""
import copy
import json
import sys

import torch

from common import MB, accuracy, cpu_time, dev, get_cnn, gpu_time, load_fmnist

model = get_cnn()
Xte, Yte = load_fmnist(False)
out = {}

# ---------- 1) train() 和 eval() ----------
x0 = Xte[:1]
batch = Xte[:64]                                           # 第 0 张图和另外 63 张图放在一起
m = copy.deepcopy(model)                                   # 训练模式的前向会改写 BN 的统计量，用副本做实验
with torch.no_grad():
    m.train()
    alone_t = m(x0)[0]
    in_batch_t = m(batch)[0]
    m.eval()
    alone_e = m(x0)[0]
    in_batch_e = m(batch)[0]
d_train = (alone_t - in_batch_t).abs().max().item()
d_eval = (alone_e - in_batch_e).abs().max().item()
print("1) 同一张图，单独送进去和夹在 64 张图里送进去，输出的最大差：")
print(f"   train() 模式：{d_train:.3f}（单独：{alone_t.argmax().item()} 号类，批里：{in_batch_t.argmax().item()} 号类）")
print(f"   eval() 模式： {d_eval:.1e}")


def acc_train_mode(bs, n=2000):
    mm = copy.deepcopy(model).train()
    with torch.no_grad():
        hit = sum((mm(Xte[k:k + bs]).argmax(1) == Yte[k:k + bs]).sum().item() for k in range(0, n, bs))
    return hit / n


acc_eval = accuracy(model, Xte[:2000], Yte[:2000])
acc_t1, acc_t100 = acc_train_mode(1), acc_train_mode(100)
print(f"   前 2000 张测试图的准确率：eval() {acc_eval:.3f}，忘了 eval()、每批 100 张 {acc_t100:.3f}，"
      f"\n   忘了 eval()、每批 1 张 {acc_t1:.3f}")
out["modes"] = dict(d_train=round(d_train, 3), d_eval=float(f"{d_eval:.1e}"),
                    acc=[round(acc_eval, 3), round(acc_t100, 3), round(acc_t1, 3)])

# ---------- 2) 不记录梯度 ----------
xb = Xte[:256]


def peak(fn):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    y = fn()
    torch.cuda.synchronize()
    p = torch.cuda.max_memory_allocated() - base
    del y
    return p / MB


def plain():
    return model(xb)


def nograd():
    with torch.no_grad():
        return model(xb)


def infer():
    with torch.inference_mode():
        return model(xb)


rows = []
for name, fn in [("普通前向（记录计算图）", plain), ("torch.no_grad()", nograd), ("torch.inference_mode()", infer)]:
    mem = peak(fn)
    ms = gpu_time(lambda: fn(), n=30)
    rows.append([name, round(mem, 1), round(ms, 2)])
print("\n2) 256 张图前向一次：")
print("   方式" + " " * 22 + "显存峰值 MB   用时 ms")
for name, mem, ms in rows:
    w = sum(2 if ord(c) > 0x2e80 else 1 for c in name)
    print(f"   {name}{' ' * (26 - w)}{mem:9.1f}  {ms:8.2f}")
out["grad"] = rows

# ---------- 3) 批次大小：延迟和吞吐 ----------
print("\n3) 一次送进去几张图：GPU 上每批的用时和每秒处理的图片数")
print("   批次      每批 ms     每秒张数")
curve = []
with torch.inference_mode():
    for bs in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]:
        xb = Xte[:bs]
        ms = gpu_time(lambda: model(xb), n=50)
        curve.append([bs, round(ms, 3), round(bs / ms * 1000)])
        print(f"   {bs:4d}  {ms:10.3f}  {bs / ms * 1000:11,.0f}")
    mc = copy.deepcopy(model).cpu()
    xc = Xte[:1].cpu()
    cpu1 = cpu_time(lambda: mc(xc), n=50)
print(f"   对照：CPU 上一张图 {cpu1:.3f} ms")
out["curve"] = curve
out["cpu1"] = round(cpu1, 3)

if "--json" in sys.argv:
    with open(sys.argv[sys.argv.index("--json") + 1], "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
