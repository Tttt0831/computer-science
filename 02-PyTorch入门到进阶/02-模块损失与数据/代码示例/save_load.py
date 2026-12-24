"""阶段 02 第 1 章：state_dict 的保存与加载，以及 train / eval 模式。"""
import os
import tempfile
import torch
from torch import nn

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Dropout(p=0.5), nn.Linear(8, 2))

# 1) state_dict：名字 -> 张量 的有序字典，只有数据，没有代码
sd = model.state_dict()
for k, v in sd.items():
    print(f"  {k:10s} {tuple(v.shape)}")

path = os.path.join(tempfile.gettempdir(), "tiny_model.pt")
torch.save(sd, path)
print("文件大小:", os.path.getsize(path), "字节")

# 加载：先按同样的结构建一个模型，再把参数填进去
model2 = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Dropout(p=0.5), nn.Linear(8, 2))
print("加载结果:", model2.load_state_dict(torch.load(path, weights_only=True)))
x = torch.randn(3, 4)
model.eval(); model2.eval()
print("两个模型输出一致?", torch.allclose(model(x), model2(x)))

# 结构对不上时会报错
try:
    nn.Linear(4, 9).load_state_dict({"weight": sd["0.weight"], "bias": sd["0.bias"]})
except RuntimeError as e:
    msg = str(e).splitlines()[1].strip()
    print("结构不匹配:", msg.replace(" from checkpoint, ", " from checkpoint,\n    "))

# 2) train / eval：Dropout 在两种模式下行为不同
drop = nn.Dropout(p=0.5)
v = torch.ones(10)
drop.train()
print("train 模式:", drop(v).tolist())    # 约一半置 0，其余乘 2（保持期望不变）
drop.eval()
print("eval  模式:", drop(v).tolist())    # 原样通过
print("model.training =", model.training, "| 子模块也跟着切换:", model[2].training)
