"""阶段 02 第 3 章：num_workers 对一个 epoch 耗时的影响。
用 sleep 模拟“读一张图并解码要 4 ms”“模型算一批要 40 ms”，只看流水线的效果。"""
import time
import torch
from torch.utils.data import DataLoader, Dataset

LOAD_MS, STEP_MS = 4, 40


class SlowDataset(Dataset):
    def __len__(self):
        return 256

    def __getitem__(self, i):
        time.sleep(LOAD_MS / 1000)          # 模拟读文件 + 解码
        return torch.zeros(3, 32, 32), i % 10


def run(num_workers):
    loader = DataLoader(SlowDataset(), batch_size=32, shuffle=True,
                        num_workers=num_workers, persistent_workers=num_workers > 0)
    times = []
    for epoch in range(2):
        t0 = time.perf_counter()
        for x, y in loader:
            time.sleep(STEP_MS / 1000)      # 模拟一步训练（GPU 计算）
        times.append(time.perf_counter() - t0)
    return times


if __name__ == "__main__":                  # Windows 和 macOS 上用多进程必须有这一行
    print(f"每批 32 个样本：读取 32 × {LOAD_MS} = {32 * LOAD_MS} ms，计算 {STEP_MS} ms，共 8 批")
    for nw in (0, 1, 2, 4, 8):
        t1, t2 = run(nw)
        print(f"num_workers={nw}:  第 1 个 epoch {t1:5.2f} s（含启动）  第 2 个 epoch {t2:5.2f} s")
