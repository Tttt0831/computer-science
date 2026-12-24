"""重试与退避。
第 1 部分：一个重试装饰器：只重试临时性的错误，等待时间指数增长并加随机抖动。
第 2 部分：模拟 100 个客户端同时请求一个刚出故障的服务，比较三种重试策略。
用法：python retry_backoff.py [数据另存为.json]"""
import functools
import json
import random
import sys
import time
import unicodedata
from pathlib import Path


def retry(tries=5, base=0.1, cap=2.0,
          on=(ConnectionError, TimeoutError), rng=random):
    """最多试 tries 次。第 k 次失败后等 uniform(0, min(cap, base·2^(k-1))) 秒。
    只有 on 里列出的（临时性的）错误才重试，其他错误直接抛出。"""
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            for attempt in range(1, tries + 1):
                try:
                    return fn(*args, **kwargs)
                except on as e:
                    if attempt == tries:
                        raise
                    delay = rng.uniform(0, min(cap, base * 2 ** (attempt - 1)))
                    print(f"  第 {attempt} 次失败：{e}；等 {delay:.2f} 秒再试")
                    time.sleep(delay)
        return wrapper
    return deco


# ---------- 第 2 部分：模拟 ----------
CLIENTS, CAP, TICK = 100, 20, 0.1     # 100 个客户端；服务每 0.1 秒最多处理 20 个请求
DEADLINE = 300                         # 每个客户端最多坚持 30 秒（300 个时间片）
BASE, MAX_DELAY = 1, 50                # 退避从 0.1 秒开始，最长 5 秒


def served(load):
    """负载不超过容量时全部处理；超载时，多出来的请求也在消耗资源（排队、超时），
    能成功处理的个数降到 容量 × 容量/负载。"""
    return load if load <= CAP else round(CAP * CAP / load)


def delay(strategy, k, rng):
    """第 k 次失败后等几个时间片。"""
    if strategy == "immediate":
        return 1
    d = min(MAX_DELAY, BASE * 2 ** (k - 1))
    if strategy == "backoff":
        return d
    return max(1, round(rng.uniform(0, d)))          # jitter：在 0 到 d 之间随机


def simulate(strategy, outage, seed):
    """返回每个时间片的 (请求数, 成功数)，以及每个客户端成功的时间片（失败为 None）。"""
    rng = random.Random(seed)
    nxt = [0] * CLIENTS                               # 下一次发请求的时间片
    fails = [0] * CLIENTS
    done = [None] * CLIENTS
    load, ok = [0] * DEADLINE, [0] * DEADLINE
    for t in range(DEADLINE):
        senders = [c for c in range(CLIENTS) if done[c] is None and nxt[c] == t]
        load[t] = len(senders)
        winners = set(rng.sample(senders, served(len(senders)))) if t >= outage else set()
        ok[t] = len(winners)
        for c in senders:
            if c in winners:
                done[c] = t
            else:
                fails[c] += 1
                nxt[c] = t + delay(strategy, fails[c], rng)
    return load, ok, done


NAMES = {"immediate": "立刻重试", "backoff": "指数退避", "jitter": "指数退避+抖动"}


def summary(load, ok, done):
    finished = [t for t in done if t is not None]
    return {"requests": sum(load), "succeeded": len(finished), "peak": max(load),
            "last": (max(finished) + 1) * TICK if len(finished) == CLIENTS else None}


def width(text):
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)


def row(cells, widths=(14, 8, 14, 14, 14)):
    """第一列左对齐，其余右对齐；中文按两格算。"""
    out = cells[0] + " " * (widths[0] - width(cells[0]))
    return out + "".join(" " * (w - width(c)) + c for c, w in zip(cells[1:], widths[1:]))


def main():
    print("1) 重试装饰器")
    rng = random.Random(1)
    calls = {"n": 0}

    @retry(rng=rng)
    def download():
        calls["n"] += 1
        if calls["n"] <= 3:
            raise ConnectionError("连接被重置")
        return "下载完成"

    @retry(rng=rng)
    def load_config():
        raise ValueError("配置文件格式错误")

    @retry(tries=4, rng=rng)
    def always_down():
        raise TimeoutError("服务无响应")

    for fn in (download, load_config, always_down):
        print(f"{fn.__name__}()")
        t0 = time.perf_counter()
        try:
            print(f"  成功：{fn()}", end="")
        except Exception as e:
            print(f"  放弃：{type(e).__name__}: {e}", end="")
        print(f"（用时 {time.perf_counter() - t0:.2f} 秒）")

    print()
    print(f"2) {CLIENTS} 个客户端同时请求一个刚出故障的服务（每 0.1 秒最多处理 {CAP} 个），")
    print("   每个客户端最多坚持 30 秒。每种情况模拟 20 次，取平均：")
    data = {"cap": CAP, "tick": TICK, "clients": CLIENTS, "runs": {}}
    for outage_s in (1, 3, 6):
        outage = round(outage_s / TICK)
        print(f"故障持续 {outage_s} 秒")
        print("  " + row(["策略", "总请求", "成功的客户端", "每个成功发了", "全部成功用时"]))
        for s, name in NAMES.items():
            rs = [summary(*simulate(s, outage, seed)) for seed in range(20)]
            req = sum(r["requests"] for r in rs) / 20
            suc = sum(r["succeeded"] for r in rs) / 20
            lasts = [r["last"] for r in rs if r["last"] is not None]
            last = f"{sum(lasts) / len(lasts):.1f} 秒" if len(lasts) == 20 else \
                ("做不到" if not lasts else f"{len(lasts)}/20 次做到")
            print("  " + row([name, f"{req:.0f}", f"{suc:.1f}", f"{req / suc:.1f} 次", last]))
            load, ok, done = simulate(s, outage, 0)
            data["runs"][f"{outage_s}-{s}"] = {"load": load, "ok": ok, **summary(load, ok, done)}
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    main()
