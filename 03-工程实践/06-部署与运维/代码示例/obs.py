"""第 3 章用到的观测工具，从零写：结构化日志、计数器、直方图、追踪。
真实的系统里这些由 OpenTelemetry、Prometheus 之类的库来做，原理一样。"""
import contextvars
import itertools
import json
import threading
import time
from contextlib import contextmanager

T0 = time.perf_counter()
_span = contextvars.ContextVar("span", default=None)
_ids = itertools.count(1)


def now_ms():
    return (time.perf_counter() - T0) * 1e3


class Log:
    """结构化日志：每行一个 JSON，自动带上当前的追踪编号。"""

    def __init__(self):
        self.lines, self.lock = [], threading.Lock()

    def __call__(self, level, msg, **kv):
        sp = _span.get()
        rec = {"t_ms": round(now_ms(), 1), "level": level, "msg": msg}
        if sp:
            rec["trace"] = sp["trace"]
        rec.update(kv)
        with self.lock:
            self.lines.append(json.dumps(rec, ensure_ascii=False))


class Counter:
    def __init__(self, name):
        self.name, self.v, self.lock = name, {}, threading.Lock()

    def inc(self, n=1, **labels):
        key = tuple(sorted(labels.items()))
        with self.lock:
            self.v[key] = self.v.get(key, 0) + n


class Histogram:
    """固定分桶的直方图：只记每个桶里有几个，不记每个值。"""

    def __init__(self, name, buckets):
        self.name, self.b = name, list(buckets)
        self.counts = [0] * (len(self.b) + 1)       # 最后一个桶是 +Inf
        self.n, self.sum, self.lock = 0, 0.0, threading.Lock()

    def observe(self, v):
        i = next((k for k, ub in enumerate(self.b) if v <= ub), len(self.b))
        with self.lock:
            self.counts[i] += 1
            self.n += 1
            self.sum += v

    def quantile(self, q):
        """和 Prometheus 的 histogram_quantile 一样：在所在的桶里线性插值。"""
        rank, seen = q * self.n, 0
        for i, c in enumerate(self.counts):
            if seen + c >= rank and c:
                lo = self.b[i - 1] if i else 0.0
                if i == len(self.b):
                    return lo                         # 落在 +Inf 桶，只能报下界
                return lo + (self.b[i] - lo) * (rank - seen) / c
            seen += c
        return float("nan")


class Tracer:
    """追踪：一个请求是一棵 span 树，每个 span 记开始、结束和父节点。"""

    def __init__(self):
        self.spans, self.lock = [], threading.Lock()

    @contextmanager
    def span(self, name, **attrs):
        parent = _span.get()
        sid = next(_ids)
        s = {"trace": parent["trace"] if parent else f"{sid:06x}", "id": sid,
             "parent": parent["id"] if parent else None, "name": name,
             "start": now_ms(), "end": None, "attrs": attrs}
        tok = _span.set(s)
        try:
            yield s
        except Exception as e:
            s["error"] = type(e).__name__
            raise
        finally:
            s["end"] = now_ms()
            _span.reset(tok)
            with self.lock:
                self.spans.append(s)

    def traces(self):
        by = {}
        for s in self.spans:
            by.setdefault(s["trace"], []).append(s)
        return by


def waterfall(spans, width=40):
    """把一个追踪画成文字瀑布图。"""
    spans = sorted(spans, key=lambda s: s["start"])
    t0 = min(s["start"] for s in spans)
    t1 = max(s["end"] for s in spans)
    depth, rows = {}, []
    for s in spans:
        depth[s["id"]] = depth.get(s["parent"], -1) + 1
        a = int((s["start"] - t0) / (t1 - t0) * width)
        b = max(a + 1, int((s["end"] - t0) / (t1 - t0) * width))
        name = "  " * depth[s["id"]] + s["name"]
        bar = " " * a + "█" * (b - a) + " " * (width - b)
        rows.append(f"{name:<12}{bar} {s['end'] - s['start']:7.2f} ms")
    return rows
