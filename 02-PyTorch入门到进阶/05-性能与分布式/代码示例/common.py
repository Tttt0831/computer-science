"""阶段 05 的公用部分：复用阶段 04 的小 GPT 和课程语料，作为本阶段各个实验的“工作负载”。

阶段 04 的模型是 E=192、L=4、T=128（210 万参数）；这里默认用一个大一些的版本
E=384、L=6、T=256（约 1130 万参数），让显存和速度的差别更明显。"""
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "04-CNN与Transformer" / "代码示例"))
from corpus import load_corpus  # noqa: E402
from gpt import GPT  # noqa: E402

dev = "cuda" if torch.cuda.is_available() else "cpu"
CFG = dict(T=256, E=384, L=6, H=6, p=0.1)


def load_data():
    """返回 (字符表, 训练集, 验证集)，划分方式和阶段 04 相同：每 500 个字符一段，每 10 段取 1 段作验证。"""
    text = load_corpus()
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text])
    chunks = data.split(500)
    train = torch.cat([c for i, c in enumerate(chunks) if i % 10 != 9])
    val = torch.cat(chunks[9::10])
    return chars, train, val


def batcher(d, B, T, gen):
    """从一维的字符编号序列里随机截 B 段长 T 的文字，目标是右移一位。"""
    def get():
        ix = torch.randint(len(d) - T - 1, (B,), generator=gen)
        x = torch.stack([d[i:i + T] for i in ix])
        y = torch.stack([d[i + 1:i + T + 1] for i in ix])
        return x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
    return get


def make_model(V, **kw):
    cfg = {**CFG, **kw}
    return GPT(V, **cfg).to(dev)


def gpu_time(fn, n=10, warmup=3):
    """在 GPU 上正确计时：先预热，再用同步包住 n 次调用，返回每次的平均毫秒数。"""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / n * 1000


MB = 2 ** 20
