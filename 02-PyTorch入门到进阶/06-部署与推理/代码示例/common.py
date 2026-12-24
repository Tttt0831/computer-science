"""阶段 06 的公用部分。
两个“要交付的模型”：
  - FashionMNIST 上的小 CNN（结构和阶段 04 第 1 章相同），第一次用到时训练 3 个 epoch，存成 fmnist_cnn.pt；
  - 阶段 04 第 3 章训练好的字符级小 GPT（tiny_gpt.pt），直接读取。"""
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

HERE = Path(__file__).resolve().parent
STAGE04 = HERE.parents[1] / "04-CNN与Transformer" / "代码示例"
DATA = HERE.parents[1] / "data"
sys.path.insert(0, str(STAGE04))
from corpus import load_corpus  # noqa: E402
from gpt import GPT  # noqa: E402

dev = "cuda" if torch.cuda.is_available() else "cpu"
MEAN, STD = 0.286, 0.353                                   # 训练时用的归一化常数：它们也是模型的一部分
CLASSES = ["T恤", "裤子", "套头衫", "连衣裙", "外套", "凉鞋", "衬衫", "运动鞋", "包", "短靴"]
CNN_PATH = HERE / "fmnist_cnn.pt"


def load_fmnist(train, normalize=True, device=dev):
    """返回 (图片, 标签)。图片形状 (N, 1, 28, 28)；normalize=False 时是 0~1 的原始像素。"""
    from torchvision import datasets
    ds = datasets.FashionMNIST(DATA, train=train, download=True)
    x = ds.data.float().div(255).unsqueeze(1)
    if normalize:
        x = (x - MEAN) / STD
    return x.to(device), ds.targets.to(device)


def block(cin, cout):
    return [nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU()]


def cnn():
    return nn.Sequential(
        *block(1, 32), *block(32, 32), nn.MaxPool2d(2),
        *block(32, 64), *block(64, 64), nn.MaxPool2d(2),
        *block(64, 128), nn.AdaptiveAvgPool2d(1),
        nn.Flatten(), nn.Linear(128, 10))


def train_classifier(model, X, Y, epochs=3, bs=128, lr=1e-3, seed=0, loss_fn=None, step_hook=None):
    """最普通的训练循环；loss_fn(model, xb, idx) 可以换成别的损失（蒸馏要用）。"""
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(X), device=X.device)
        for k in range(0, len(perm), bs):
            b = perm[k:k + bs]
            loss = loss_fn(model, X[b], b) if loss_fn else F.cross_entropy(model(X[b]), Y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step_hook:
                step_hook(model)
    return model.eval()


@torch.no_grad()
def accuracy(model, X, Y, bs=1000):
    model.eval()
    return sum((model(X[k:k + bs]).argmax(1) == Y[k:k + bs]).sum().item() for k in range(0, len(X), bs)) / len(X)


def get_cnn():
    """读取训练好的 CNN；没有就先训练（GPU 上大约半分钟）。"""
    model = cnn().to(dev)
    if CNN_PATH.exists():
        model.load_state_dict(torch.load(CNN_PATH, map_location=dev)["model"])
        return model.eval()
    Xtr, Ytr = load_fmnist(True)
    train_classifier(model, Xtr, Ytr, epochs=3)
    torch.save({"model": model.state_dict(), "mean": MEAN, "std": STD, "classes": CLASSES}, CNN_PATH)
    print(f"（训练了 CNN 并保存到 {CNN_PATH.name}）")
    return model.eval()


def get_gpt(device=dev):
    """阶段 04 训练好的小 GPT，以及字符表和验证集（划分方式和阶段 04 相同）。"""
    ck = torch.load(STAGE04 / "tiny_gpt.pt", map_location=device)
    model = GPT(**ck["cfg"]).to(device).eval()
    model.load_state_dict(ck["model"])
    chars = ck["chars"]
    stoi = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in load_corpus()])
    val = torch.cat(data.split(500)[9::10])
    return model, chars, stoi, val


@torch.no_grad()
def gpt_val_loss(model, val, n_batches=20, B=32, device=dev):
    """固定的 20 个验证批次上的平均损失（同一个随机种子，所以不同版本的模型可以直接比较）。"""
    g = torch.Generator().manual_seed(123)
    T = model.T
    tot = 0.0
    for _ in range(n_batches):
        ix = torch.randint(len(val) - T - 1, (B,), generator=g)
        x = torch.stack([val[i:i + T] for i in ix]).to(device)
        y = torch.stack([val[i + 1:i + T + 1] for i in ix]).to(device)
        tot += model(x, y)[1].item()
    return tot / n_batches


def gpu_time(fn, n=20, warmup=5):
    """GPU 上正确计时：预热，再用同步包住 n 次调用，返回每次的平均毫秒数。"""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / n * 1000


def cpu_time(fn, n=20, warmup=3):
    for _ in range(warmup):
        fn()
    t = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t) / n * 1000


def quant_sym(x, bits, dim=None, group=None):
    """对称量化再还原：q = round(x / s)，s = max|x| / (2^(bits-1) - 1)。
    dim=None：整个张量一个 s；dim=1：每行一个 s；group=g：每行每 g 个数一个 s。"""
    qmax = 2 ** (bits - 1) - 1
    shape = x.shape
    if group:
        x = x.reshape(-1, group)
        amax = x.abs().amax(1, keepdim=True)
    elif dim is not None:
        amax = x.abs().amax(dim, keepdim=True)
    else:
        amax = x.abs().max()
    s = amax.clamp_min(1e-12) / qmax
    return (torch.clamp(torch.round(x / s), -qmax, qmax) * s).reshape(shape)


def quant_asym(x, bits):
    """非对称量化：把 [min, max] 映射到 0 ~ 2^bits - 1，零点 z 让 0 也能被精确表示。"""
    qmax = 2 ** bits - 1
    lo, hi = x.min(), x.max()
    s = (hi - lo) / qmax
    z = torch.round(-lo / s)
    return (torch.clamp(torch.round(x / s) + z, 0, qmax) - z) * s


MB = 2 ** 20
