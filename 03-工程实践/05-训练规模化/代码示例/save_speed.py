"""第 2 章第 5 节：存一次检查点要多久，训练要停多久。
一个约 5400 万参数的全连接网络，加上 AdamW 的两份状态，检查点约 640 MB。
每次写盘之后都调用 fsync，确认数据真的落到了磁盘上（否则可能还在操作系统的缓存里）。
1) 同步存：写完才继续训练
2) 异步存：先把状态拷贝一份到内存（训练只停这么久），再让后台线程慢慢写
3) 分片：4 个线程各写四分之一
4) 训练 40 步，每 10 步存一次：同步和异步各让每一步慢了多少
在空闲的机器上运行，计时才准。"""
import json
import os
import sys
import tempfile
import threading
import time

import torch
import torch.nn.functional as F
from torch import nn

torch.set_num_threads(4)


def build():
    torch.manual_seed(0)
    layers = [nn.Linear(784, 4096), nn.ReLU()]
    for _ in range(3):
        layers += [nn.Linear(4096, 4096), nn.ReLU()]
    model = nn.Sequential(*layers, nn.Linear(4096, 10))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    return model, opt


def step(model, opt, x, y):
    loss = F.cross_entropy(model(x), y)
    opt.zero_grad()
    loss.backward()
    opt.step()


def write(obj, path):
    with open(path, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())


def state(model, opt):
    return {"model": model.state_dict(), "optim": opt.state_dict()}


def snapshot(obj):
    """把所有张量拷贝一份：之后训练改动原来的张量，不会影响正在写盘的这一份。"""
    if isinstance(obj, torch.Tensor):
        return obj.detach().clone()
    if isinstance(obj, dict):
        return {k: snapshot(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [snapshot(v) for v in obj]
    return obj


def shards(sd, k):
    """按张量大小把模型和优化器状态分成 k 份，每份大小差不多。"""
    items = [("model." + n, t) for n, t in sd["model"].items()]
    for pid, st in sd["optim"]["state"].items():
        items += [(f"optim.{pid}.{n}", t) for n, t in st.items()
                  if isinstance(t, torch.Tensor)]
    parts = [dict() for _ in range(k)]
    sizes = [0] * k
    for n, t in sorted(items, key=lambda it: -it[1].numel()):
        i = sizes.index(min(sizes))
        parts[i][n] = t
        sizes[i] += t.numel() * t.element_size()
    return parts


def main():
    out = {}
    tmp = tempfile.mkdtemp()
    model, opt = build()
    x, y = torch.randn(64, 784), torch.randint(0, 10, (64,))
    step(model, opt, x, y)                    # 先走一步，优化器状态才会建立
    n = sum(p.numel() for p in model.parameters())
    sd = state(model, opt)
    path = os.path.join(tmp, "ck.pt")
    write(sd, path)                                        # 预热一次
    size = os.path.getsize(path)
    print(f"1) 参数 {n / 1e6:.1f} M，检查点 {size / 1e6:.0f} MB"
          "（权重 + AdamW 的两份状态）")
    ts = []
    for _ in range(3):
        t = time.time()
        write(state(model, opt), path)
        ts.append(time.time() - t)
    sync = min(ts)
    print(f"   同步存：{sync:.2f} 秒（三次里最快的），"
          f"约 {size / sync / 1e6:.0f} MB/s")

    t = time.time()
    snap = snapshot(state(model, opt))
    copy = time.time() - t
    t = time.time()
    write(snap, path)
    bg = time.time() - t
    print(f"2) 异步存：拷贝到内存 {copy:.2f} 秒（训练只停这么久），"
          f"后台写盘 {bg:.2f} 秒")

    print("3) 分成几片，几个线程同时写")
    for k in [2, 4]:
        parts = shards(state(model, opt), k)
        t = time.time()
        th = [threading.Thread(target=write,
                               args=(p, os.path.join(tmp, f"s{i}.pt")))
              for i, p in enumerate(parts)]
        [h.start() for h in th]
        [h.join() for h in th]
        out[f"shard{k}"] = time.time() - t
        print(f"   分成 {k} 片、{k} 个线程：{out[f'shard{k}']:.2f} 秒")

    print("4) 训练 40 步，第 10、20、30 步之后存检查点；每一步的耗时（秒）")
    trace = {}
    for mode in ["none", "sync", "async"]:
        model, opt = build()
        step(model, opt, x, y)
        times, worker = [], None
        for s in range(1, 41):
            t = time.time()
            step(model, opt, x, y)
            if s % 10 == 0 and mode == "sync":
                write(state(model, opt), path)
            if s % 10 == 0 and mode == "async":
                if worker:
                    worker.join()                          # 上一次还没写完，就等它
                snap = snapshot(state(model, opt))
                worker = threading.Thread(target=write, args=(snap, path))
                worker.start()
            times.append(time.time() - t)
        if worker:
            worker.join()
        trace[mode] = times
        base = sorted(times)[len(times) // 2]
        name = {"none": "不存    ", "sync": "同步存  ", "async": "异步存  "}[mode]
        print(f"   {name}40 步合计 {sum(times):6.2f}   一般的一步 {base:.3f}"
              f"   最慢的一步 {max(times):.3f}")
    out.update({"params": n, "bytes": size, "sync": sync, "copy": copy, "bg": bg,
                "trace": trace})
    if len(sys.argv) > 1:
        json.dump(out, open(sys.argv[1], "w", encoding="utf-8"))
    for f in os.listdir(tmp):
        os.remove(os.path.join(tmp, f))
    os.rmdir(tmp)


if __name__ == "__main__":
    main()
