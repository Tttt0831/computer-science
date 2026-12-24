"""阶段 02 第 3 章：自定义 Dataset、DataLoader 的打乱与分批、collate 补齐变长序列、划分数据集。"""
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset, random_split


class Shipping(Dataset):
    """第 1 章的运费数据：按下标返回 (重量, 运费)。"""
    def __init__(self):
        self.x = torch.tensor([0.5, 1.0, 1.4, 2.0, 2.3, 2.9, 3.4, 4.0, 1.7, 3.1])
        self.y = torch.tensor([8.9, 8.8, 11.8, 13.7, 15.0, 17.5, 18.7, 21.9, 12.6, 18.2])

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


ds = Shipping()
print("样本数:", len(ds), "| 第 3 条:", tuple(round(v.item(), 1) for v in ds[3]))

# 1) 不打乱：按顺序切
loader = DataLoader(ds, batch_size=4, shuffle=False)
r1 = lambda b: [round(v, 1) for v in b[0].tolist()]        # 只看重量，保留 1 位小数
print("不打乱:", [r1(b) for b in loader])
print("每批形状:", [tuple(b[0].shape) for b in loader])

# 2) 打乱：每个 epoch 重新排列
g = torch.Generator().manual_seed(0)
loader = DataLoader(ds, batch_size=4, shuffle=True, generator=g, drop_last=True)
for epoch in range(2):
    print(f"epoch {epoch} 打乱 + drop_last:", [r1(b) for b in loader])


# 3) 变长序列：默认的 collate 无法把长度不同的张量叠起来
class Sentences(Dataset):
    data = [[5, 2, 8], [3, 9], [7, 1, 4, 6, 2], [4]]
    def __len__(self):
        return len(self.data)
    def __getitem__(self, i):
        return torch.tensor(self.data[i])


try:
    next(iter(DataLoader(Sentences(), batch_size=4)))
except RuntimeError as e:
    print("默认 collate 报错:\n   ", e)


def pad_collate(batch):
    lengths = torch.tensor([len(s) for s in batch])
    padded = pad_sequence(batch, batch_first=True, padding_value=0)   # 用 0 补到一样长
    mask = torch.arange(padded.size(1))[None, :] < lengths[:, None]   # True 表示真实词元
    return padded, mask


padded, mask = next(iter(DataLoader(Sentences(), batch_size=4, collate_fn=pad_collate)))
print("补齐后:", padded.tolist())
print("掩码:  ", mask.int().tolist())

# 4) 划分：用固定种子，保证每次划分一样
train, val, test = random_split(range(1000), [0.7, 0.15, 0.15], generator=torch.Generator().manual_seed(42))
print("训练/验证/测试:", len(train), len(val), len(test), "| 训练集前 5 个下标:", list(train)[:5])
