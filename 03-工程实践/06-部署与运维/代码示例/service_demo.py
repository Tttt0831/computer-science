"""第 3 章第 1 节：日志、指标与追踪。
一个真的小服务：解析请求 → 校验文本 → 查缓存 → 模型（numpy 矩阵乘）→ 写 SQLite。
依次处理 3000 个请求，三种观测信号都记下来，然后像排查故障那样用它们：
1) 指标：发现 p99 很高，还有一些错误
2) 追踪：慢请求的时间花在哪一步
3) 日志：按追踪编号找到这些请求的细节，看出是谁、发了什么
4) 代价：日志和追踪有多大；只采样 1% 会不会把慢请求漏掉
5) 标签的基数：按客户端、按请求编号分组，指标的时间序列会变成多少条"""
import json
import random
import re
import shutil
import sqlite3
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np

from obs import Counter, Histogram, Log, Tracer, now_ms, waterfall

WORDS = ("the model is good bad slow fast great answer question order refund "
         "please thanks hello price today help me my you this that").split()
BOT = ["please answer my question!", "refund my money right now!",
       "why does nobody answer me!", "this service is not working!",
       "i have been waiting forever!"]
BUCKETS = [0.5, 1, 2.5, 5, 10, 25, 50, 100, 250, 500, 1000]     # 毫秒
TEXT_OK = re.compile(r"^(\w+\s?)*$")          # “只能是单词和空格”——写法有问题


class Service:
    def __init__(self, db_path, seed=0):
        self.db = sqlite3.connect(db_path)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("CREATE TABLE preds(id INTEGER PRIMARY KEY, client, label)")
        self.cache = {}
        rng = np.random.default_rng(seed)
        self.W = [rng.standard_normal((512, 512)).astype(np.float32) / 23
                  for _ in range(6)]
        self.log, self.tracer = Log(), Tracer()
        self.requests = Counter("requests_total")
        self.latency = Histogram("latency_ms", BUCKETS)

    def model(self, text):
        x = np.zeros((len(text.split()), 512), np.float32)
        for i, w in enumerate(text.split()):
            x[i, zlib.crc32(w.encode()) % 512] = 1.0
        for W in self.W:
            x = np.tanh(x @ W)
        return int(x.sum() > 0)

    def handle(self, body, client):
        t0, status, text = now_ms(), "ok", ""
        with self.tracer.span("request", client=client) as root:
            try:
                with self.tracer.span("parse"):
                    text = json.loads(body)["text"]
                with self.tracer.span("validate"):
                    if not TEXT_OK.match(text):
                        text = re.sub(r"[^\w\s]", "", text)
                with self.tracer.span("cache") as sp:
                    label = self.cache.get(text)
                    sp["attrs"]["hit"] = label is not None
                if label is None:
                    with self.tracer.span("model"):
                        label = self.cache[text] = self.model(text)
                with self.tracer.span("db"):
                    self.db.execute("INSERT INTO preds(client, label) VALUES(?, ?)",
                                    (client, label))
                    self.db.commit()
            except (json.JSONDecodeError, KeyError) as e:
                status = "bad_request"
                self.log("warn", "无法解析请求", client=client,
                         error=type(e).__name__, body=body[:30])
            ms = now_ms() - t0
            root["attrs"]["status"] = status
            self.requests.inc(route="/predict", status=status)
            self.latency.observe(ms)
            self.log("info", "请求完成", client=client, status=status,
                     ms=round(ms, 2), text=text[:40])
        return status, ms


def workload(n, seed=1):
    """n 个请求，来自 50 个客户端；bot-7 偶尔发带感叹号的长句子。"""
    rng, reqs = random.Random(seed), []
    seen = []
    for i in range(n):
        client = f"user-{rng.randrange(50)}"
        if rng.random() < 0.3 and seen:
            text = rng.choice(seen)                     # 重复的请求，命中缓存
        else:
            text = " ".join(rng.choice(WORDS) for _ in range(rng.randint(3, 12)))
            seen.append(text)
        body = json.dumps({"text": text})
        r = rng.random()
        if r < 0.01:
            body = body[:-3]                            # 发来的 JSON 不完整
        elif r < 0.025:
            client, body = "bot-7", json.dumps({"text": rng.choice(BOT)})
        reqs.append((body, client))
    return reqs


def wrap_json(r, width=76, indent="   "):
    """把一条 JSON 日志按字段折成几行，方便在页面上看。"""
    parts = [json.dumps({k: v}, ensure_ascii=False)[1:-1] for k, v in r.items()]
    lines, cur = [], "{"
    for i, p in enumerate(parts):
        p += "," if i < len(parts) - 1 else "}"
        if len(cur) + len(p) + 1 > width and cur != "{":
            lines.append(cur)
            cur = " " + p
        else:
            cur += ("" if cur == "{" else " ") + p
    lines.append(cur)
    return "\n".join(indent + x for x in lines)


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def main():
    out = {}
    tmp = Path(tempfile.mkdtemp())             # 数据库放在临时目录里，最后删掉
    svc = Service(tmp / "preds.db")
    reqs = workload(3000)
    results = [svc.handle(body, client) for body, client in reqs]
    lat = [ms for _, ms in results]

    print("1) 指标：3000 个请求")
    for key, v in sorted(svc.requests.v.items()):
        print(f"   requests_total{{{','.join(f'{k}={x}' for k, x in key)}}} = {v}")
    h = svc.latency
    print(f"   latency_ms 直方图（{len(BUCKETS)} 个桶）估出的分位数：")
    qs = {}
    for q in [0.5, 0.9, 0.99, 0.999]:
        qs[q] = (h.quantile(q), pct(lat, q))
        name = f"p{q * 100:g}"
        print(f"      {name:<6}{qs[q][0]:7.2f} ms（按每个请求算的真实值 "
              f"{qs[q][1]:7.2f}）")
    mean = h.sum / h.n
    below = sum(x < mean for x in lat) / len(lat)
    print(f"   平均 {mean:.2f} ms，{below:.0%} 的请求比平均值快；"
          f"\n   p99 是中位数的 {qs[0.99][1] / qs[0.5][1]:.1f} 倍")
    counts = {dict(k)["status"]: v for k, v in svc.requests.v.items()}
    out["metrics"] = {"counts": counts, "buckets": BUCKETS, "hist": h.counts,
                      "mean": mean,
                      "q": {str(q): v for q, v in qs.items()}}

    print("\n2) 追踪：每一步各花了多少时间")
    traces = svc.tracer.traces()
    dur = {t: next(s for s in sp if s["parent"] is None)
           for t, sp in traces.items()}
    order = sorted(traces, key=lambda t: dur[t]["end"] - dur[t]["start"])
    slow = order[-len(order) // 100:]                   # 最慢的 1%

    def share(ids):
        tot = {}
        for t in ids:
            for s in traces[t]:
                if s["parent"] is not None:
                    tot[s["name"]] = tot.get(s["name"], 0) + s["end"] - s["start"]
        return tot

    all_t, slow_t = share(order), share(slow)
    print("   步骤          全部请求的平均   最慢 1% 的平均")
    rows = []
    for name in ["parse", "validate", "cache", "model", "db"]:
        a, b = all_t.get(name, 0) / len(order), slow_t.get(name, 0) / len(slow)
        rows.append([name, a, b])
        print(f"   {name:<10}{a:14.3f} ms{b:14.3f} ms")
    out["spans"] = rows
    t_slow, t_mid = order[-1], order[len(order) // 2]
    for tag, t in [("最慢的一个请求", t_slow), ("一个中位数的请求", t_mid)]:
        print(f"   {tag}（追踪 {t}）：")
        for row in waterfall(traces[t]):
            print("      " + row)
    keys = ("id", "parent", "name", "start", "end")
    out["waterfall"] = {tag: [{k: s[k] for k in keys} for s in traces[t]]
                        for tag, t in [("slow", t_slow), ("mid", t_mid)]}

    print("\n3) 日志：按追踪编号把最慢的 1% 找出来")
    ids = set(slow)
    recs = [json.loads(x) for x in svc.log.lines]
    hits = [r for r in recs if r.get("trace") in ids]
    by_client = {}
    for r in hits:
        by_client[r["client"]] = by_client.get(r["client"], 0) + 1
    top = sorted(by_client.items(), key=lambda kv: -kv[1])
    print(f"   {len(slow)} 个慢请求按客户端数一下：" +
          "，".join(f"{c} {n} 个" for c, n in top[:4]) +
          ("……" if len(top) > 4 else ""))
    for r in sorted(hits, key=lambda r: -r["ms"])[:2]:
        print(wrap_json(r))
    bots = [ms for (b, c), ms in zip(reqs, lat) if c == "bot-7"]
    print(f"   bot-7 一共 {len(bots)} 个请求，最快 {min(bots):.1f} ms；"
          f"文本都以感叹号结尾")
    print("   校验用的正则 ^(\\w+\\s?)*$ 遇到不匹配的结尾会回溯，"
          "\n   要试的拆分方式随字母数指数增长")
    bad = [r for r in recs if r["level"] == "warn"]
    print(f"   另外还有 {len(bad)} 条 warn 日志：{bad[0]['msg']}，例如")
    print(wrap_json(bad[0]))
    out["slow_clients"] = by_client

    print("\n4) 代价")
    log_bytes = sum(len(x.encode()) + 1 for x in svc.log.lines)
    n_spans = len(svc.tracer.spans)
    span_bytes = sum(len(json.dumps(s).encode()) for s in svc.tracer.spans)
    print(f"   日志 {len(svc.log.lines):,} 行，{log_bytes / 1024:.0f} KB，"
          f"每个请求 {log_bytes / len(reqs):.0f} 字节")
    print(f"   追踪 {n_spans:,} 个 span，{span_bytes / 1024:.0f} KB，"
          f"每个请求 {span_bytes / len(reqs):.0f} 字节")
    print(f"   按每秒 1000 个请求算，一天的日志 "
          f"{log_bytes / len(reqs) * 1000 * 86400 / 2 ** 30:.0f} GB，"
          f"追踪 {span_bytes / len(reqs) * 1000 * 86400 / 2 ** 30:.0f} GB")
    rng = random.Random(2)
    thr = pct(lat, 0.99)
    head = {t for t in order if rng.random() < 0.01}
    tail = {t for t in order
            if dur[t]["end"] - dur[t]["start"] >= thr
            or dur[t]["attrs"]["status"] != "ok" or rng.random() < 0.01}
    errs = {t for t in order if dur[t]["attrs"]["status"] != "ok"}
    samp = {}
    for name, keep in [("请求开始时随机留 1%", head),
                       ("请求结束后再决定：慢的、出错的全留，其余留 1%", tail)]:
        print(f"   {name}")
        k_slow, k_err = len(keep & ids), len(keep & errs)
        print(f"      留下 {len(keep)} 个追踪，最慢 1% 里留下 {k_slow}/{len(ids)}，"
              f"出错的留下 {k_err}/{len(errs)}")
        samp[name] = [len(keep), k_slow, len(ids), k_err, len(errs)]
    out["cost"] = {"log_bytes": log_bytes, "span_bytes": span_bytes,
                   "n": len(reqs), "sampling": samp}

    print("\n5) 标签的基数：同一个计数器，按什么分组")
    lines = [r for r in recs if r["msg"] == "请求完成"]
    card = {}
    for name, key in [("路由 × 状态", lambda r: (r["status"],)),
                      ("再加上客户端", lambda r: (r["status"], r["client"])),
                      ("再加上请求的文本",
                       lambda r: (r["status"], r["client"], r["text"]))]:
        card[name] = len({key(r) for r in lines})
        print(f"   {name:<16}{card[name]:>6} 条时间序列")
    print("   每条时间序列都要单独存、单独算；按文本、用户、请求编号这类"
          "\n   取值无穷多的字段分组，序列数跟着请求数涨。这类细节放日志和追踪里")
    out["cardinality"] = card
    if len(sys.argv) > 1:
        json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False)
    svc.db.close()
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
