"""阶段 05 第 3 章：All-Reduce 是怎样把梯度加起来的。
1) 用 4 个“工作者”（普通张量）模拟环形 All-Reduce：先 reduce-scatter，再 all-gather，检查结果等于直接求和；
2) 两种做法每个工作者要发送多少数据：全部发给一个人汇总，还是沿着环传。
python allreduce_sim.py                   # 打印结果
python allreduce_sim.py --json data.json  # 同时把网页可视化用的数据存进文件"""
import json
import sys
from pathlib import Path

import torch

JSON = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
torch.manual_seed(0)
N = 4
grads = [torch.randint(0, 10, (N,)).float() for _ in range(N)]   # 每个工作者的梯度，切成 N 块（这里每块 1 个数）
target = torch.stack(grads).sum(0)
buf = [g.clone() for g in grads]
log = [[b.tolist() for b in buf]]
sent = [0] * N

# 1a) reduce-scatter：N-1 步。第 s 步，工作者 i 把第 (i - s) 块发给 i+1，对方加到自己的那一块上
for s in range(N - 1):
    msgs = [(i, (i - s) % N, buf[i][(i - s) % N].item()) for i in range(N)]   # 同时发送
    for i, c, v in msgs:
        buf[(i + 1) % N][c] += v
        sent[i] += 1
    log.append([b.tolist() for b in buf])
# 现在工作者 i 的第 (i + 1) 块是完整的和
done = [(i + 1) % N for i in range(N)]
ok_rs = all(buf[i][done[i]] == target[done[i]] for i in range(N))

# 1b) all-gather：N-1 步。把完整的块沿着环传一圈，覆盖对方的那一块
for s in range(N - 1):
    msgs = [(i, (i + 1 - s) % N, buf[i][(i + 1 - s) % N].item()) for i in range(N)]
    for i, c, v in msgs:
        buf[(i + 1) % N][c] = v
        sent[i] += 1
    log.append([b.tolist() for b in buf])
ok = all(torch.equal(b, target) for b in buf)
print(f"1) {N} 个工作者的梯度：" + "  ".join(str([int(v) for v in g.tolist()]) for g in grads))
print(f"   直接求和：{[int(v) for v in target.tolist()]}")
print(f"   reduce-scatter {N - 1} 步后，每人手里有一块完整的和：{ok_rs}")
print(f"   all-gather {N - 1} 步后，每人都有完整的和：{ok}")
print(f"   每人一共发送 {sent[0]} 块，每块是梯度的 1/{N}，合计 {sent[0] / N} 份梯度")

# 2) 通信量：梯度共 M 字节，n 个工作者
print("\n2) 通信量（以一份梯度的大小 M 为单位）：")
print("   工作者数   汇总到一个人：那个人收、发各     环形：每人收、发各")
rows = []
for n in [2, 4, 8, 16, 64]:
    root = n - 1                                           # 收 n-1 份梯度，再把结果发给 n-1 个人
    ring = 2 * (n - 1) / n                                 # reduce-scatter 和 all-gather 各 (n-1)/n
    rows.append([n, root, round(ring, 3)])
    print(f"   {n:>6}     {root:>14} M                {ring:6.3f} M")
print("   环形的每人通信量不超过 2M，几乎和人数无关；")
print("   汇总的做法，那一个人的通信量随人数线性增长，成为瓶颈。")
if JSON:                                                   # 网页可视化用的数据
    Path(JSON).write_text(json.dumps({"log": log, "target": target.tolist(), "rows": rows}, ensure_ascii=False), encoding="utf-8")
