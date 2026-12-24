"""阶段 06 第 3 章：静态批处理和连续批处理（在 GPU 上真的跑，模型是阶段 04 的小 GPT）。
64 个请求同时到达，提示 8 ~ 32 个字，各要生成 4 ~ 96 个字（短的多，长的少）。
1) 三种调度：一个一个来；静态批处理（16 个一批，等这批最长的生成完再换下一批）；
   连续批处理（16 个槽位，哪个请求生成完了，下一步就放新请求进来）；
2) 每个请求生成的文字，和它单独生成时是否一样。
加 --json FILE 把画图用的数据（每个槽位的时间线）存下来。"""
import json
import sys
import time
from collections import deque

import torch

from common import dev, get_gpt
from llm_infer import GraphedDecode, KVCache, forward_cached, generate_cached

torch.backends.cuda.matmul.allow_tf32 = False
model, chars, stoi, val = get_gpt()
g = torch.Generator().manual_seed(0)
reqs = []
for i in range(64):
    P = int(torch.randint(8, 33, (1,), generator=g))
    s = int(torch.randint(len(val) - P, (1,), generator=g))
    n = int(4 * 24 ** torch.rand(1, generator=g).item())     # 4 ~ 96，对数均匀
    reqs.append({"id": i, "prompt": val[s:s + P].to(dev)[None], "n": n})


def serve(B, policy):
    """B 个槽位。policy："static" 全空了才放下一批；"continuous" 有空就放。"""
    cache = KVCache(model, B)
    step = GraphedDecode(model, cache, B)
    tok = torch.zeros(B, 1, dtype=torch.long, device=dev)    # 每个槽位最新的词元
    pos = torch.zeros(B, dtype=torch.long, device=dev)       # 它在序列里的位置
    act = torch.zeros(B, dtype=torch.long, device=dev)       # 槽位里有没有请求
    slots, queue, out, info = [None] * B, deque(reqs), {}, {}
    steps = busy = t_pre = 0
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    def admit(b):                                    # 放一个新请求进第 b 个槽位
        r = queue.popleft()
        logits = forward_cached(model, r["prompt"], cache.slot(b), 0,
                                last_only=True)
        tok[b, 0] = logits[0, -1].argmax()           # 预填充，得到第一个字
        pos[b], act[b], slots[b] = r["prompt"].shape[1], 1, r
        out[r["id"]] = [tok[b, 0].item()]            # .item() 会等 GPU 算完
        info[r["id"]] = {"slot": b, "s0": steps, "ttft": time.perf_counter() - t0}

    while queue or any(r is not None for r in slots):
        if policy == "continuous" or all(r is None for r in slots):
            for b in range(B):                       # 1. 空槽位放新请求
                if slots[b] is None and queue:
                    ta = time.perf_counter()
                    admit(b)
                    t_pre += time.perf_counter() - ta
        nxt = step(tok, pos)[:, -1].argmax(-1)       # 2. 所有槽位一起前进一步
        tok[:, 0] = nxt
        pos += act
        steps += 1
        nl = nxt.tolist()
        for b, r in enumerate(slots):                # 3. 收下结果，生成完的腾出槽位
            if r is None:
                continue
            busy += 1
            out[r["id"]].append(nl[b])
            if len(out[r["id"]]) == r["n"]:
                info[r["id"]].update(s1=steps, done=time.perf_counter() - t0)
                slots[b], act[b], pos[b] = None, 0, 0
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    m = {"wall": wall, "steps": steps, "util": busy / (steps * B), "pre": t_pre}
    return out, info, m


ntok = sum(r["n"] for r in reqs)
print(f"1) 64 个请求，一共要生成 {ntok} 个字；每个最少 {min(r['n'] for r in reqs)} 个，"
      f"最多 {max(r['n'] for r in reqs)} 个，中位数 {sorted(r['n'] for r in reqs)[32]}")
print("   三种调度（槽位利用率 = 有请求的槽位步数 ÷ 全部槽位步数）：")
print("   调度        槽位  解码步数  利用率  用时 s  字/秒  平均首字 s  平均完成 s")
J = {"n": [r["n"] for r in reqs], "runs": {}}
outs = {}
for name, B, pol in [("一个一个来", 1, "continuous"), ("静态批处理", 16, "static"),
                     ("连续批处理", 16, "continuous")]:
    serve(B, pol)                                            # 预热一遍
    out, info, m = serve(B, pol)
    outs[name] = out
    ttft = sum(v["ttft"] for v in info.values()) / 64
    done = [v["done"] for v in info.values()]
    print(f"   {name}  {B:4d}  {m['steps']:8d}  {m['util']:6.0%}  {m['wall']:6.2f}  {ntok / m['wall']:5.0f}"
          f"  {ttft:10.2f}  {sum(done) / 64:10.2f}")
    J["runs"][name] = {"B": B, **{k: round(v, 4) for k, v in m.items()},
                       "ttft": round(ttft, 4), "done": round(sum(done) / 64, 4), "max": round(max(done), 4),
                       "spans": [[v["slot"], i, v["s0"], v["s1"]] for i, v in info.items()]}

m = J["runs"]["连续批处理"]
print(f"   连续批处理的 {m['wall']:.2f} s 里，64 次预填充占 {m['pre']:.2f} s，"
      f"{m['steps']} 步解码占 {m['wall'] - m['pre']:.2f} s")

same = 0
for r in reqs:
    solo = generate_cached(model, r["prompt"], r["n"], KVCache(model, 1))[0, r["prompt"].shape[1]:]
    same += solo.tolist() == outs["连续批处理"][r["id"]] == outs["静态批处理"][r["id"]]
print(f"\n2) 和单独生成相比，静态和连续批处理生成的文字都一样的请求：{same} / 64")
dec = lambda ids: "".join(chars[i] for i in ids).replace("\n", "⏎")
cjk = lambda r: sum("\u4e00" <= c <= "\u9fff" for c in dec(r["prompt"][0].tolist()))
r = next(r for r in reqs if 15 <= r["n"] <= 40 and cjk(r) >= 0.8 * r["prompt"].shape[1])
print(f"   例如第 {r['id']} 个请求")
print(f"   提示：{dec(r['prompt'][0].tolist())}")
print(f"   生成：{dec(outs['连续批处理'][r['id']])}")
J["same"] = same

if "--json" in sys.argv:
    with open(sys.argv[sys.argv.index("--json") + 1], "w", encoding="utf-8") as f:
        json.dump({"batching_llm": J}, f, ensure_ascii=False)
