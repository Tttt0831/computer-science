"""阶段 02 第 2 章：logits、softmax 与交叉熵。"""
import math
import torch
import torch.nn.functional as F
from torch import nn

logits = torch.tensor([2.0, 1.0, 0.1])            # 模型对 3 个类别的原始得分
p = torch.softmax(logits, dim=0)
print("softmax:", [round(v, 3) for v in p.tolist()], "和 =", round(p.sum().item(), 3))
print("所有 logits 加 100 后:", [round(v, 3) for v in torch.softmax(logits + 100, dim=0).tolist()])

# 交叉熵 = -log(正确类别的概率)
for label in range(3):
    print(f"正确类别是 {label}：交叉熵 = -log({p[label]:.3f}) = {-math.log(p[label]):.3f}")

# nn.CrossEntropyLoss 直接吃 logits 和整数标签，内部自己做 log_softmax
batch_logits = torch.tensor([[2.0, 1.0, 0.1], [0.5, 2.5, 0.0]])
labels = torch.tensor([0, 1])
ce = nn.CrossEntropyLoss()(batch_logits, labels)
manual = -torch.log_softmax(batch_logits, dim=1)[torch.arange(2), labels].mean()
print("CrossEntropyLoss =", round(ce.item(), 4), "| 手算 =", round(manual.item(), 4))

# 刚初始化的 10 分类模型：每类概率约 0.1，损失应约为 ln(10)
torch.manual_seed(0)
model = nn.Linear(784, 10)
x = torch.randn(256, 784) * 0.1
y = torch.randint(0, 10, (256,))
print("初始损失 =", round(F.cross_entropy(model(x), y).item(), 3), "| ln(10) =", round(math.log(10), 3))

# 常见错误：先 softmax 再交给 CrossEntropyLoss（相当于做了两次 softmax）
wrong = nn.CrossEntropyLoss()(torch.softmax(batch_logits, dim=1), labels)
print("错误地先做 softmax：", round(wrong.item(), 4))

# 数值稳定：logits 很大时，直接按定义算会溢出
big = torch.tensor([1000.0, 0.0])
naive = torch.exp(big) / torch.exp(big).sum()
print("按定义算 softmax([1000, 0]):", naive.tolist(), "| torch.softmax:", torch.softmax(big, 0).tolist())
