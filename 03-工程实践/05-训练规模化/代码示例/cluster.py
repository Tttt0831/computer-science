"""第 1 章：从零写的 GPU 集群调度模拟器（离散事件模拟）。

集群由若干节点组成，每个节点 8 张 GPU。一个作业申请 g 张 GPU：
g ≤ 8 时必须放在同一个节点上（卡之间要用节点内的高速互联）；
g > 8 时必须是 8 的倍数，占用整节点。
三种调度策略：
  fifo      严格先来先服务：队首放不下，后面的都等着
  greedy    按到达顺序，谁放得下谁先跑（大作业可能一直等）
  backfill  EASY 回填：给队首预留最早能开始的时刻，后面的作业只要现在放得下、
            而且按申请的时长能在那个时刻之前结束，就可以先跑
两种放置方式：pack 放进刚好够的节点（剩下的卡集中），spread 放进最空的节点。"""
import heapq
from dataclasses import dataclass, field

import numpy as np

GPUS_PER_NODE = 8


@dataclass(eq=False)
class Job:
    id: int
    submit: float          # 提交时刻（小时）
    gpus: int              # 申请的卡数
    runtime: float         # 实际运行时长
    limit: float           # 申请的时长上限（用户估计，≥ 实际时长）
    start: float = None
    end: float = None
    slots: list = field(default_factory=list)   # [(节点, 卡号), ...]


def fits(free, g, placement="pack"):
    """free[i] 是节点 i 空闲的卡号集合。返回放得下 g 张卡的位置，否则返回 None。"""
    if g > GPUS_PER_NODE:
        whole = [i for i, f in enumerate(free) if len(f) == GPUS_PER_NODE]
        if len(whole) < g // GPUS_PER_NODE:
            return None
        return [(i, c) for i in whole[:g // GPUS_PER_NODE] for c in sorted(free[i])]
    ok = [i for i, f in enumerate(free) if len(f) >= g]
    if not ok:
        return None
    pick = min if placement == "pack" else max
    i = pick(ok, key=lambda i: (len(free[i]), i))
    return [(i, c) for c in sorted(free[i])[:g]]


def shadow_time(now, free, running, g, placement):
    """队首作业最早什么时候能开始：按申请的时长，
    依次假设正在跑的作业结束、放回它们的卡。"""
    f = [set(s) for s in free]
    for job in sorted(running, key=lambda r: (r.start + r.limit, r.id)):
        for n, c in job.slots:
            f[n].add(c)
        if fits(f, g, placement):
            return max(now, job.start + job.limit)
    return float("inf")


def simulate(jobs, nodes, policy="fifo", placement="pack"):
    """模拟到所有作业结束。返回作业列表（填好 start、end、slots）和时间线统计。"""
    jobs = [Job(j.id, j.submit, j.gpus, j.runtime, j.limit) for j in jobs]
    free = [set(range(GPUS_PER_NODE)) for _ in range(nodes)]
    events = [(j.submit, 1, j.id) for j in jobs]    # (时刻, 0=结束 1=到达, 作业)
    heapq.heapify(events)
    queue, running, busy_area, last, now = [], set(), 0.0, 0.0, 0.0
    blocked = 0.0          # 空闲卡总数够、却因为分散在不同节点而放不下队首的时间
    by_id = {j.id: j for j in jobs}
    total = nodes * GPUS_PER_NODE

    def start(job, slots):
        job.start, job.slots = now, slots
        for n, c in slots:
            free[n].discard(c)
        running.add(job)
        heapq.heappush(events, (now + job.runtime, 0, job.id))

    while events:
        t, kind, jid = heapq.heappop(events)
        used = total - sum(len(f) for f in free)
        busy_area += used * (t - last)
        if queue and fits(free, queue[0].gpus, placement) is None \
                and total - used >= queue[0].gpus:
            blocked += t - last
        last = now = t
        job = by_id[jid]
        if kind == 0:
            job.end = now
            running.discard(job)
            for n, c in job.slots:
                free[n].add(c)
        else:
            queue.append(job)
        if events and events[0][0] == now:
            continue                          # 同一时刻的事件处理完再调度
        if policy == "fifo":
            while queue and (s := fits(free, queue[0].gpus, placement)):
                start(queue.pop(0), s)
        elif policy == "greedy":
            for j in list(queue):
                if s := fits(free, j.gpus, placement):
                    queue.remove(j)
                    start(j, s)
        elif policy == "backfill":
            while queue and (s := fits(free, queue[0].gpus, placement)):
                start(queue.pop(0), s)
            if queue:
                shadow = shadow_time(now, free, running, queue[0].gpus, placement)
                for j in list(queue[1:]):
                    if now + j.limit > shadow:
                        continue
                    if s := fits(free, j.gpus, placement):
                        queue.remove(j)
                        start(j, s)
    span = max(j.end for j in jobs) - min(j.submit for j in jobs)
    return jobs, {"util": busy_area / (total * span), "blocked": blocked / span,
                  "span": span}


def stats(jobs, warm=0.1):
    """平均等待时间等：去掉最早的 10% 作业（集群刚开始是空的，等待偏短）。"""
    js = sorted(jobs, key=lambda j: j.submit)[int(len(jobs) * warm):]
    w = [j.start - j.submit for j in js]
    small = [j.start - j.submit for j in js if j.gpus < 8]
    huge = [j.start - j.submit for j in js if j.gpus >= 32]
    m = lambda a: sum(a) / len(a) if a else 0.0
    return {"wait": m(w), "wait_small": m(small), "wait32": m(huge),
            "max32": max(huge, default=0.0), "p95": sorted(w)[int(0.95 * len(w))],
            "n": len(js)}


SIZES = [1, 2, 4, 8, 16, 32]
PROBS = [0.55, 0.12, 0.10, 0.13, 0.06, 0.04]


def workload(n, load, nodes, seed=0, sizes=SIZES, probs=PROBS,
             median=1.0, sigma=1.2, cap=48.0):
    """随机生成 n 个作业。卡数按 probs 抽；时长服从对数正态分布
    （中位数 median 小时，长尾，最长 cap 小时）；到达间隔服从指数分布，
    速率取得让“申请的卡·小时 / 集群的卡·小时”= load。
    申请的时长上限是实际时长的 1 到 2 倍：用户总会多报一些，免得作业被提前杀掉。"""
    rng = np.random.default_rng(seed)
    gpus = rng.choice(sizes, n, p=probs)
    runtime = np.minimum(rng.lognormal(np.log(median), sigma, n), cap)
    rate = load * nodes * GPUS_PER_NODE / float((gpus * runtime).mean())
    submit = np.cumsum(rng.exponential(1 / rate, n))
    limit = runtime * rng.uniform(1.0, 2.0, n)
    return [Job(i, float(submit[i]), int(gpus[i]), float(runtime[i]),
                float(limit[i])) for i in range(n)]
