"""第 2 章第 2 节：滚动、蓝绿与金丝雀。在本机真的启动 app.py 的多个实例，
一边用 8 个线程持续发请求（每秒约 160 个），一边把 4 个 v1 实例换成 v2：
1) 停机发布：先全部停掉，再全部启动
2) 滚动发布：一次换一个；先摘流量再停，和直接停掉比较
3) 蓝绿发布：先启动一整套 v2，就绪以后一次切换
4) 金丝雀：先给一个新实例 10%、再 25% 的流量，没问题再启动其余新实例、全部切过去
5) 金丝雀发现问题：新版本有 5% 的请求出错，自动回滚
每种做法都记下客户端看到的每个请求：哪个版本答的、成功还是失败。"""
import http.client
import json
import random
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RATE, THREADS = 160, 8


class Replica:
    def __init__(self, port, version, bug=0.0):
        self.port, self.version, self.alive = port, version, True
        self.p = subprocess.Popen(
            [sys.executable, str(HERE / "app.py"), "--port", str(port),
             "--version", version, "--bug", str(bug)],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)

    def wait_ready(self):
        assert self.p.stdout.readline().strip() == "ready"
        while True:                                   # 就绪检查：/health 返回 200
            try:
                c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=1)
                c.request("GET", "/health")
                if c.getresponse().status == 200:
                    return
            except OSError:
                time.sleep(0.05)

    def stop(self):
        self.alive = False
        self.p.kill()
        self.p.wait()


class Pool:
    """负载均衡器的后端列表：每个请求按权重随机选一个实例。"""

    def __init__(self):
        self.lock, self.items = threading.Lock(), []

    def set(self, items):
        with self.lock:
            self.items = list(items)

    def pick(self, rng):
        with self.lock:
            if not self.items:
                return None
            reps, ws = zip(*self.items)
        return rng.choices(reps, ws)[0]

    def usable(self):
        """列表里还活着的实例数：停掉了却没摘掉的，请求发过去会失败。"""
        with self.lock:
            return sum(1 for r, _ in self.items if r.alive)


class Load:
    """THREADS 个线程，每个按固定间隔发请求，复用到每个实例的长连接。"""

    def __init__(self, pool):
        self.pool, self.rec, self.stop_ = pool, [], False
        self.t0, self.n = time.perf_counter(), 0
        self.lock = threading.Lock()
        self.ts = [threading.Thread(target=self.worker, args=(i,), daemon=True)
                   for i in range(THREADS)]
        for t in self.ts:
            t.start()

    def worker(self, i):
        rng, conns = random.Random(i), {}
        gap = THREADS / RATE
        nxt = time.perf_counter() + i * gap / THREADS
        while not self.stop_:
            time.sleep(max(0.0, nxt - time.perf_counter()))
            nxt += gap
            with self.lock:
                self.n += 1
                rid = self.n
            r = self.pool.pick(rng)
            t = time.perf_counter() - self.t0
            if r is None:
                self.rec.append((t, None, "无实例"))
                continue
            try:
                c = conns.get(r.port) or http.client.HTTPConnection(
                    "127.0.0.1", r.port, timeout=1)
                conns[r.port] = c
                c.request("GET", f"/predict?id={rid}")
                resp = c.getresponse()
                body = json.loads(resp.read())
                self.rec.append((t, body["version"], resp.status))
            except (OSError, http.client.HTTPException):
                conns.pop(r.port, None)
                self.rec.append((t, r.version, "连接失败"))

    def finish(self):
        self.stop_ = True
        for t in self.ts:
            t.join()
        return sorted(self.rec)


def start_all(ports, version, bug=0.0):
    reps = [Replica(p, version, bug) for p in ports]
    for r in reps:
        r.wait_ready()
    return reps


class Ctx:
    """发布过程的上下文：负载均衡器、正在运行的实例数、事件记录。"""

    def __init__(self, pool, load):
        self.pool, self.load, self.events = pool, load, []
        self.n = self.peak = self.min_ok = pool.usable()

    def note(self, text):
        self.events.append((round(time.perf_counter() - self.load.t0, 2), text))

    def started(self, k=1):
        self.n += k
        self.peak = max(self.peak, self.n)

    def stopped(self, k=1):
        self.n -= k
        self.min_ok = min(self.min_ok, self.pool.usable())

    def route(self, items):
        self.pool.set(items)
        self.min_ok = min(self.min_ok, self.pool.usable())


def run(name, strategy):
    v1 = start_all(range(8101, 8105), "v1")
    pool = Pool()
    pool.set([(r, 1) for r in v1])
    load = Load(pool)
    ctx = Ctx(pool, load)
    time.sleep(1.0)
    ctx.note("开始发布")
    try:
        left = strategy(ctx, v1)
    finally:
        time.sleep(1.0)
        rec = load.finish()
    for r in left:
        r.stop()
    bad = sum(1 for _, _, s in rec if s != 200)
    dur = ctx.events[-1][0] - ctx.events[0][0]
    print(f"   {name}：发布用了 {dur:.1f} 秒，{len(rec)} 个请求，失败 {bad} 个"
          f"（{bad / len(rec):.2%}）")
    print(f"     最多同时运行 {ctx.peak} 个实例，"
          f"最少时只有 {ctx.min_ok} 个能用的实例在接流量")
    kinds = {}
    for _, _, s in rec:
        if s != 200:
            kinds[str(s)] = kinds.get(str(s), 0) + 1
    if kinds:
        why = "，".join(f"{k} {v} 个" for k, v in kinds.items())
        print(f"     失败的原因：{why}")
    return {"events": ctx.events, "rec": [[round(t, 3), v, s] for t, v, s in rec],
            "peak": ctx.peak, "min_ok": ctx.min_ok, "fail": bad, "n": len(rec)}


def recreate(ctx, v1):
    ctx.route([])
    for r in v1:
        r.stop()
    ctx.stopped(4)
    ctx.note("v1 全部停掉")
    v2 = start_all(range(8201, 8205), "v2")
    ctx.started(4)
    ctx.route([(r, 1) for r in v2])
    ctx.note("v2 全部就绪")
    return v2


def rolling(drain):
    def go(ctx, v1):
        cur = [(r, 1) for r in v1]
        for i, old in enumerate(v1):
            if drain:                                 # 先摘流量，等手上的请求做完
                cur = [x for x in cur if x[0] is not old]
                ctx.route(cur)
                time.sleep(0.2)
            old.stop()
            ctx.stopped()
            ctx.note(f"停掉 v1 #{i + 1}")
            new = Replica(8201 + i, "v2")
            ctx.started()
            new.wait_ready()
            cur = [x for x in cur if x[0] is not old] + [(new, 1)]
            ctx.route(cur)
            ctx.note(f"v2 #{i + 1} 就绪")
        return [r for r, _ in cur]
    return go


def blue_green(ctx, v1):
    v2 = [Replica(p, "v2") for p in range(8201, 8205)]
    ctx.started(4)
    for r in v2:
        r.wait_ready()
    ctx.note("绿色（v2）全部就绪")
    ctx.route([(r, 1) for r in v2])
    ctx.note("一次切换")
    time.sleep(0.5)
    for r in v1:
        r.stop()
    ctx.stopped(4)
    ctx.note("停掉蓝色（v1）")
    return v2


def canary(bug, steps=(0.1, 0.25), watch=5.0, limit=0.01):
    """先启动 1 个新版本实例，按比例给它流量，每一步观察 watch 秒：新版本的
    错误率比老版本高出 limit 以上就回滚。都通过了，再启动其余的新实例，
    一次切换过去（和蓝绿的最后一步一样），最后下线老版本。"""
    def go(ctx, v1):
        c = Replica(8301, "v2", bug)
        ctx.started()
        c.wait_ready()
        for share in steps:
            w = len(v1) * share / (1 - share)         # 让新版本得到 share 的流量
            ctx.route([(r, 1) for r in v1] + [(c, w)])
            ctx.note(f"新版本 {share:.0%}")
            t0 = time.perf_counter() - ctx.load.t0
            time.sleep(watch)
            rec = [x for x in list(ctx.load.rec) if x[0] >= t0]
            err = {}
            for v in ("v1", "v2"):
                s = [st for _, ver, st in rec if ver == v]
                err[v] = sum(1 for st in s if st != 200) / max(1, len(s))
            if err["v2"] - err["v1"] > limit:
                ctx.route([(r, 1) for r in v1])
                ctx.note(f"新版本错误率 {err['v2']:.1%}，回滚")
                c.stop()
                ctx.stopped()
                return v1
        rest = [Replica(8302 + i, "v2", bug) for i in range(len(v1) - 1)]
        ctx.started(len(rest))
        for r in rest:
            r.wait_ready()
        new = [c] + rest
        ctx.route([(r, 1) for r in new])
        ctx.note("新版本 100%")
        time.sleep(0.5)                               # 等老实例上的请求处理完
        for r in v1:
            r.stop()
        ctx.stopped(len(v1))
        ctx.note("老版本全部下线")
        return new
    return go


def main():
    out = {}
    plans = [("停机发布", recreate), ("滚动，直接停掉", rolling(False)),
             ("滚动，先摘流量", rolling(True)), ("蓝绿", blue_green),
             ("金丝雀", canary(0.0)), ("金丝雀，新版有问题", canary(0.05))]
    print(f"1)–5) 4 个 v1 实例换成 v2，客户端每秒约 {RATE} 个请求")
    for name, fn in plans:
        out[name] = run(name, fn)
    if len(sys.argv) > 1:
        json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False)


if __name__ == "__main__":
    main()
