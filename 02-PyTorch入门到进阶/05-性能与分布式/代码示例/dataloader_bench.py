"""阶段 05 第 2 章：数据加载会不会拖慢训练。
FashionMNIST 加上随机裁剪和旋转（在 CPU 上逐张处理），训练一个小 CNN。
分别测：只加载数据、只训练模型、两者一起；以及 DataLoader 用 0、1、2、4 个工作进程。
python dataloader_bench.py                   # 打印结果（约 2 分钟）
python dataloader_bench.py --json data.json  # 同时把网页可视化用的数据存进文件"""
import json
import sys
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision import transforms as Tr

ROOT = Path(__file__).resolve().parents[2] / "data"
BS, NB = 256, 40                                           # 每次测 40 个批次


def cnn():
    blk = lambda i, o: [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU()]
    return nn.Sequential(*blk(1, 32), *blk(32, 32), nn.MaxPool2d(2), *blk(32, 64), *blk(64, 64), nn.MaxPool2d(2),
                         nn.Flatten(), nn.Linear(64 * 7 * 7, 10))


def main():
    JSON = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
    tf = Tr.Compose([Tr.RandomResizedCrop(28, scale=(0.7, 1.0)), Tr.RandomRotation(15), Tr.ToTensor(), Tr.Normalize((0.286,), (0.353,))])
    ds = datasets.FashionMNIST(ROOT, train=True, download=True, transform=tf)
    dev = "cuda"
    torch.manual_seed(0)
    model = cnn().to(dev)
    opt = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)

    def train_step(x, y):
        loss = nn.functional.cross_entropy(model(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    def measure(workers, mode):
        dl = DataLoader(ds, batch_size=BS, shuffle=True, num_workers=workers, pin_memory=True,
                        generator=torch.Generator().manual_seed(0))
        t0 = time.perf_counter()
        it = iter(dl)
        x, y = next(it)                                    # 第一个批次：包括启动工作进程的时间
        first = time.perf_counter() - t0
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(NB):
            x, y = next(it)
            if mode == "train":
                train_step(x.to(dev, non_blocking=True), y.to(dev, non_blocking=True))
        torch.cuda.synchronize()
        return first, BS * NB / (time.perf_counter() - t0)

    x, y = next(iter(DataLoader(ds, batch_size=BS)))
    x, y = x.to(dev), y.to(dev)
    for _ in range(5):
        train_step(x, y)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(NB):
        train_step(x, y)                                   # 同一个批次反复训练：数据完全不花时间
    torch.cuda.synchronize()
    gpu_only = BS * NB / (time.perf_counter() - t0)
    print(f"1) 只训练模型（同一个批次反复用）：{gpu_only:7.0f} 张/秒")
    rows = []
    print("\n2) 工作进程   只加载数据    加载 + 训练    第一个批次要等")
    for w in [0, 1, 2, 4]:
        f1, load = measure(w, "load")
        f2, both = measure(w, "train")
        rows.append([w, round(load), round(both), round(f2, 2)])
        print(f"   {w:>4}       {load:7.0f} 张/秒  {both:7.0f} 张/秒   {f2:6.2f} 秒")
    print("\n   一起跑时，速度取决于两者中慢的那个：数据跟不上时，GPU 在等。")
    if JSON:                                               # 网页可视化用的数据
        Path(JSON).write_text(json.dumps({"gpu": round(gpu_only), "rows": rows}, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":                                 # Windows 上的工作进程要重新导入本文件，必须有这一行
    main()
