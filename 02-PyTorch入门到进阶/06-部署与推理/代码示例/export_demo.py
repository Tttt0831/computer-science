"""阶段 06 第 1 章：要交付什么，怎样导出。
1) 检查点里有什么：参数、缓冲区，以及它缺了什么（模型的代码、预处理）；
2) 预处理不一致：同一个模型，输入的归一化方式不同，准确率差多少；
3) torch.export：把模型导出成不依赖 Python 代码的计算图，在另一个进程里只用 torch 加载运行。
python export_demo.py                   # 打印结果
python export_demo.py --json data.json  # 同时把网页可视化用的数据存进文件"""
import json
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import torch
from torch.export import Dim, export

from common import CNN_PATH, MEAN, STD, accuracy, get_cnn, load_fmnist

model = get_cnn().cpu()
out = {}

# ---------- 1) 检查点里有什么 ----------
sd = torch.load(CNN_PATH, map_location="cpu")
params = dict(model.named_parameters())
bufs = dict(model.named_buffers())
n_par = sum(p.numel() for p in params.values())
n_buf = sum(b.numel() for b in bufs.values())
print("1) fmnist_cnn.pt 里存了什么：")
print(f"   键：{', '.join(sd.keys())}；文件 {CNN_PATH.stat().st_size / 1024:.0f} KB")
print(f"   model 里有 {len(sd['model'])} 个张量：{len(params)} 个参数张量（{n_par:,} 个数），"
      f"{len(bufs)} 个缓冲区（{n_buf:,} 个数）")
print("   缓冲区是 BatchNorm 的 running_mean、running_var 和计数，推理时要用，但不参与训练")
print("   没有存的：模型的结构（要靠 common.py 里的 cnn() 重建）")
out["ckpt"] = dict(kb=round(CNN_PATH.stat().st_size / 1024), n=len(sd["model"]), np=len(params), npar=n_par,
                   nb=len(bufs), nbuf=n_buf)

# ---------- 2) 预处理不一致 ----------
raw, Y = load_fmnist(False, normalize=False, device="cpu")          # 0~1 的原始像素
cases = [("和训练时一样：(x - 0.286) / 0.353", (raw - MEAN) / STD),
         ("忘了归一化：直接送 0~1 的像素", raw),
         ("忘了除以 255：送 0~255 的像素再归一化", (raw * 255 - MEAN) / STD),
         ("用了 ImageNet 的常数：(x - 0.485) / 0.229", (raw - 0.485) / 0.229)]
print("\n2) 同一个模型，输入的预处理不同，测试准确率：")
pre = []
for name, x in cases:
    a = accuracy(model, x, Y)
    pre.append([name, round(a, 4)])
    w = sum(2 if ord(c) > 0x2e80 else 1 for c in name)
    print(f"   {name}{' ' * (44 - w)}{a:.4f}")
out["pre"] = pre

# ---------- 3) torch.export ----------
Xte = (raw - MEAN) / STD
batch = Dim("batch", min=1, max=1024)
ep = export(model, (Xte[:4].clone(),), dynamic_shapes={"input": {0: batch}})   # 批次这一维允许变化
ops = Counter(str(n.target).replace("aten.", "").replace(".default", "")
              for n in ep.graph.nodes if n.op == "call_function")
print("\n3) torch.export 得到的计算图，用到的算子：")
items = [f"{k} × {v}" for k, v in ops.items()]
print("   " + "，".join(items[:4]) + "，")
print("   " + "，".join(items[4:]))
tmp = Path(tempfile.mkdtemp())
torch.export.save(ep, tmp / "cnn.pt2")
torch.save(Xte[:1000], tmp / "x.pt")
size = (tmp / "cnn.pt2").stat().st_size / 1024
print(f"   保存成 cnn.pt2：{size:.0f} KB（计算图 + 权重 + 缓冲区）")

# 另起一个进程：只 import torch，不 import common.py，也没有 cnn() 的定义
child = r"""
import sys, torch
ep = torch.export.load(sys.argv[1])
m = ep.module()
x = torch.load(sys.argv[2])
with torch.no_grad():
    y1 = m(x[:1])
    y = m(x)
torch.save(y, sys.argv[3])
print(tuple(y1.shape), tuple(y.shape))
"""
res = subprocess.run([sys.executable, "-c", child, str(tmp / "cnn.pt2"), str(tmp / "x.pt"), str(tmp / "y.pt")],
                     capture_output=True, text=True, cwd=tmp)
shapes = res.stdout.strip()
y_child = torch.load(tmp / "y.pt")
with torch.no_grad():
    y_ref = model(Xte[:1000])
diff = (y_child - y_ref).abs().max().item()
same = (y_child.argmax(1) == y_ref.argmax(1)).float().mean().item()
print(f"   新进程里加载运行，输入 1 张和 1000 张，输出形状 {shapes}")
print(f"   和原模型相比：输出最大差 {diff:.1e}，预测类别一致的比例 {same:.0%}")
out["export"] = dict(ops=[[k, v] for k, v in ops.items()], kb=round(size), diff=float(f"{diff:.1e}"))

if "--json" in sys.argv:
    with open(sys.argv[sys.argv.index("--json") + 1], "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
