"""第 3 章第 5 节：过载保护。
还是上一节的服务：4 个工作线程，满负荷每秒约 400 个。
客户端最多等 300 毫秒，超时就放弃；放弃以后服务端才做完的请求，等于白做。
1) 150% 的负载持续 10 秒，比较五种做法：不设防、限制队列长度、丢掉已经超时的请求、
   两者都用、后进先出。看每秒有多少请求在 300 毫秒内成功（有效吞吐）、白做了多少
2) 重试风暴：平时 80% 的负载，第 4 到 6 秒突然翻倍。客户端失败了立刻重试，
   和带退避、抖动、重试预算的重试比较；看负载回落以后服务能不能恢复"""
import heapq
import itertools
import json
import random
import sys
import time

from queue_lab import Pool, clock, count_arrivals, fixed_mean, open_loop, pct

C, S, TIMEOUT = 4, 0.010, 0.300


def classify(recs):
    done = [r for r in recs if r["status"] == "ok"]
    good = [r for r in done if r["end"] - r["arr"] <= TIMEOUT]
    late = [r for r in done if r["end"] - r["arr"] > TIMEOUT]
    busy = sum(r["end"] - r["start"] for r in recs if r["status"] == "ok")
    wasted = sum(r["end"] - r["start"] for r in late)
    return good, late, busy, wasted


def pad(s, w):
    """按显示宽度补空格：汉字占两格。"""
    return s + " " * (w - sum(2 if ord(c) > 0x2E80 else 1 for c in s))


def storm(cap, retry, prot, seed, dur=16):
    """平时 0.8 倍容量，第 4 到 6 秒 2 倍。retry：None / "立刻" / "退避"。"""
    pool, rng = Pool(C, **prot), random.Random(seed)
    heap, tie, t0 = [], itertools.count(), clock() + 0.05
    t = t0
    while t - t0 < dur:                                   # 先排好所有新请求的时刻
        t += rng.expovariate((2.0 if 4 <= t - t0 < 6 else 0.8) * cap)
        heapq.heappush(heap, (t, next(tie), "send", 0, None))
    sent, ok, tokens = [], [], 0.0

    def fail(att, now):
        nonlocal tokens
        if retry is None or att >= 3:
            return
        if retry == "立刻":
            heapq.heappush(heap, (now, next(tie), "send", att + 1, None))
        elif tokens >= 1:                         # 重试预算：攒够一枚才能重试
            tokens -= 1
            delay = 0.05 * 2 ** att * rng.uniform(0.5, 1.5)   # 指数退避 + 抖动
            heapq.heappush(heap, (now + delay, next(tie), "send", att + 1, None))

    while heap:
        t, _, kind, att, rec = heapq.heappop(heap)
        wait = t - clock()
        if wait > 0:
            time.sleep(wait)
        if kind == "send":
            if att == 0:
                tokens = min(tokens + 0.1, 20)            # 每个新请求攒 0.1 枚
            rec = pool.submit(t, rng.expovariate(1 / S))
            sent.append((t - t0, att))
            if rec["status"] == "rejected":
                fail(att, t)
            else:
                heapq.heappush(heap, (t + TIMEOUT, next(tie), "check", att, rec))
        else:
            if rec["status"] == "ok" and rec["end"] - rec["arr"] <= TIMEOUT:
                ok.append(rec["end"] - t0)
            else:
                fail(att, t)                              # 客户端等不及了
    pool.drain()
    pool.close()
    return sent, ok


def main():
    out = {}
    rng = random.Random(0)
    pool = Pool(C)
    open_loop(pool, 100, 3, lambda: rng.expovariate(1 / S), random.Random(1))
    pool.drain()
    pool.close()
    s_real = S + sum(r["end"] - r["start"] - r["svc"]       # 见 load_demo.py
                     for r in pool.records) / len(pool.records)
    cap = C / s_real
    print(f"每个请求平均占用 {s_real * 1e3:.2f} 毫秒，满负荷每秒 {cap:.0f} 个；"
          f"客户端最多等 {TIMEOUT * 1e3:.0f} 毫秒")
    out["cap"] = cap

    print("\n1) 每秒 {:.0f} 个请求（150%），持续 10 秒".format(1.5 * cap))
    k = int(cap * 0.1)                     # 排在第 k 个，大约要等 100 毫秒
    ways = [("不设防", {}),
            (f"队列最多 {k} 个，满了就拒绝", {"max_queue": k}),
            ("取出时已超时就丢掉", {"deadline": TIMEOUT}),
            ("两者都用", {"max_queue": k, "deadline": TIMEOUT}),
            ("后进先出", {"lifo": True})]
    res = []
    # 五种做法用同一串到达时刻、同一串耗时（均值正好是 S），差别只来自做法本身
    n_arr = count_arrivals(1.5 * cap, 10, 10)
    for name, kw in ways:
        pool = Pool(C, **kw)
        expo = random.Random(5)
        service = fixed_mean(lambda: expo.expovariate(1 / S), n_arr, S)
        open_loop(pool, 1.5 * cap, 10, service, random.Random(10))
        pool.drain()
        pool.close()
        recs = pool.records
        good, late, busy, wasted = classify(recs)
        rej = sum(r["status"] == "rejected" for r in recs)
        exp = sum(r["status"] == "expired" for r in recs)
        gl = [r["end"] - r["arr"] for r in good]
        row = {"name": name, "n": len(recs), "good": len(good), "late": len(late),
               "rejected": rej, "expired": exp, "busy": busy, "wasted": wasted,
               "p50": pct(gl, 0.5), "p99": pct(gl, 0.99)}
        res.append(row)
        print(f"   {name}")
        p50, p99 = row["p50"] * 1e3, row["p99"] * 1e3
        print(f"      成功 {len(good) / 10:4.0f} 个/秒（p50 {p50:3.0f}、"
              f"p99 {p99:3.0f} 毫秒）  超时白做 {len(late):5d}  "
              f"拒绝 {rej:4d}  丢掉 {exp:4d}")
        print(f"      工作线程忙了 {busy:5.1f} 秒，其中白做 {wasted:5.1f} 秒"
              f"（{wasted / busy:.0%}）")
    out["protect"] = res

    print("\n2) 重试风暴：平时 80%，第 4 到 6 秒 200%，16 秒后停止发新请求")
    prot = {"max_queue": k, "deadline": TIMEOUT}
    cases = [("不重试", None, {}),
             ("失败立刻重试（最多 3 次）", "立刻", {}),
             ("立刻重试 + 服务端两种保护", "立刻", prot),
             ("退避、抖动、预算 + 服务端保护", "退避", prot)]
    st = []
    for i, (name, retry, kw) in enumerate(cases):
        sent, ok = storm(cap, retry, kw, 20 + i)
        per_s = [sum(1 for t, _ in sent if s <= t < s + 1) for s in range(20)]
        ok_s = [sum(1 for t in ok if s <= t < s + 1) for s in range(20)]
        retries = sum(1 for _, a in sent if a > 0)
        rec_t = next((s for s in range(6, 16) if ok_s[s] >= 0.9 * 0.8 * cap), None)
        st.append({"name": name, "sent": per_s, "ok": ok_s, "retries": retries,
                   "recover": rec_t})
    tags = "ABCD"
    for tag, (name, _, _) in zip(tags, cases):
        print(f"   {tag} {name}")
    print("   每秒发出的请求（含重试）和每秒在期限内成功的请求：")
    print("   第几秒" + "".join(f"  {tag} 发出  成功" for tag in tags))
    for sec in range(16):
        print(f"   {sec:>6}" + "".join(f"  {c['sent'][sec]:>6}{c['ok'][sec]:>6}"
                                       for c in st))
    for tag, c in zip(tags, st):
        tail = (f"第 {c['recover']} 秒恢复" if c["recover"] is not None
                else "到第 16 秒都没恢复")
        print(f"   {tag} 重试 {c['retries']:,} 次，{tail}")
    print("   “恢复”指每秒成功的请求回到平时的九成")
    out["storm"] = st
    if len(sys.argv) > 1:
        json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False)


if __name__ == "__main__":
    main()
