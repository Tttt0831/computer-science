"""阶段 03 第 1 章：训练前的三个快速检查。"""
import math
from pathlib import Path

import torch
from torch import nn
from torchvision import datasets

ROOT = Path(__file__).resolve().parents[2] / "data"
device = "cuda" if torch.cuda.is_available() else "cpu"
ds = datasets.FashionMNIST(ROOT, train=True, download=True)
X = ds.data.float().div(255).sub(0.286).div(0.353).reshape(-1, 784).to(device)
Y = ds.targets.to(device)


def mlp():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 10)).to(device)


loss_fn = nn.CrossEntropyLoss()

# 检查 1：初始损失应约为 ln(类别数)
model = mlp()
with torch.no_grad():
    print(f"检查 1  初始损失 {loss_fn(model(X[:1000]), Y[:1000]).item():.3f}，ln(10) = {math.log(10):.3f}")

# 检查 2：模型应该能把一个小批次“背下来”，损失降到接近 0
model = mlp()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
xb, yb = X[:64], Y[:64]
for step in range(1, 501):
    loss = loss_fn(model(xb), yb)
    opt.zero_grad(); loss.backward(); opt.step()
    if loss.item() < 0.01:
        break
print(f"检查 2  64 个样本，第 {step} 步损失降到 {loss.item():.4f}")


# 检查 3：一个常见 bug——输入和标签的对应关系被打乱了
def train_eval(xs, ys, epochs=3):
    model = mlp()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(epochs):
        for k in range(5000, 60000, 128):
            loss = loss_fn(model(xs[k:k + 128]), ys[k:k + 128])
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        acc = (model(X[:5000]).argmax(1) == Y[:5000]).float().mean().item()
    return loss.item(), acc


g = torch.Generator(device=device).manual_seed(0)
wrong_y = Y[torch.randperm(len(Y), generator=g, device=device)]   # 例如：图片打乱了，标签却没跟着一起打乱
print("检查 3  正确的数据：最后损失 %.3f，验证准确率 %.3f" % train_eval(X, Y))
print("        标签错位：  最后损失 %.3f，验证准确率 %.3f" % train_eval(X, wrong_y))
