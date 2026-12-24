"""第 3 章第 4、5 节共用的小服务：c 个工作线程从一个队列里取请求。
每个请求真的要占住一个工作线程一段时间（time.sleep，相当于在等 GPU 或下游服务）。
请求按预定的时刻送进来（开环），延迟从“预定到达的时刻”算起，所以发请求的线程
就算慢了一点，也不会把排队时间藏起来。
可选的保护：队列满了就拒绝（max_queue）、取出来时已经超过期限就丢掉（deadline）、
后进先出（lifo）。"""
import collections
import random
import threading
import time

clock = time.perf_counter


def _sleep_overhead(n=30, d=0.005):
    """time.sleep 总会多睡一点（这台机器上约半毫秒）。先粗量一个初值；
    每个工作线程运行时再边睡边校正（负载不同，多睡的量也不同），
    睡的时候扣掉，这样实际耗时的均值和要求的一样。"""
    t = clock()
    for _ in range(n):
        time.sleep(d)
    return max(0.0, (clock() - t) / n - d)


OVERHEAD = _sleep_overhead()


class Pool:
    def __init__(self, c, max_queue=None, deadline=None, lifo=False):
        self.c, self.max_queue = c, max_queue
        self.deadline, self.lifo = deadline, lifo
        self.q, self.cv = collections.deque(), threading.Condition()
        self.records, self.stop = [], False
        self.stall_until = 0.0
        self.threads = [threading.Thread(target=self.worker, daemon=True)
                        for _ in range(c)]
        for t in self.threads:
            t.start()

    def submit(self, t_arr, service, done=None):
        """t_arr：预定到达的时刻；service：要占用多少秒；
        done：完成时通知的 Event。"""
        rec = {"arr": t_arr, "svc": service, "start": None, "end": None,
               "status": None, "done": done}
        with self.cv:
            if self.max_queue is not None and len(self.q) >= self.max_queue:
                rec["status"], rec["end"] = "rejected", clock()
                self.records.append(rec)
                if done:
                    done.set()
                return rec
            self.q.append(rec)
            self.cv.notify()
        return rec

    def worker(self):
        extra = OVERHEAD                  # 这个线程的 sleep 平均会多睡多久
        while True:
            with self.cv:
                while not self.q and not self.stop:
                    self.cv.wait()
                if self.stop and not self.q:
                    return
                rec = self.q.pop() if self.lifo else self.q.popleft()
            now = clock()
            if self.deadline is not None and now - rec["arr"] > self.deadline:
                rec["status"], rec["end"] = "expired", now     # 客户端早就不等了
            else:
                while clock() < self.stall_until:              # 模拟整个服务卡住
                    time.sleep(0.001)
                rec["start"] = clock()
                want = rec["svc"] - extra
                if want > 0:
                    time.sleep(want)
                rec["end"], rec["status"] = clock(), "ok"
                if want > 0:                  # 按这次实际多睡的量慢慢修正
                    extra += 0.05 * (rec["end"] - rec["start"] - want - extra)
            with self.cv:
                self.records.append(rec)
            if rec["done"]:
                rec["done"].set()

    def qlen(self):
        with self.cv:
            return len(self.q)

    def drain(self):
        while True:
            with self.cv:
                if not self.q:
                    break
            time.sleep(0.01)
        time.sleep(0.2)

    def close(self):
        with self.cv:
            self.stop = True
            self.cv.notify_all()
        for t in self.threads:
            t.join()


def open_loop(pool, rate, dur, service, rng, t0=None):
    """泊松到达：平均每秒 rate 个，持续 dur 秒。service() 给出每个请求要占多久。"""
    t0 = clock() if t0 is None else t0
    t = t0
    while True:
        t += rng.expovariate(rate)
        if t - t0 > dur:
            return t0
        wait = t - clock()
        if wait > 0:
            time.sleep(wait)
        pool.submit(t, service())


def count_arrivals(rate, dur, seed):
    """open_loop 用同一个种子会产生多少个请求（重放它的随机数）。"""
    rng, t, n = random.Random(seed), 0.0, 0
    while True:
        t += rng.expovariate(rate)
        if t > dur:
            return n
        n += 1


def fixed_mean(gen, n, mean):
    """按 gen() 的分布抽 n 个耗时，再整体缩放，让均值正好是 mean。
    几千个随机耗时的均值本身就有一两个百分点的误差，比较几种做法时会混进来。"""
    xs = [gen() for _ in range(n)]
    k = mean * n / sum(xs)
    return iter([x * k for x in xs]).__next__


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else float("nan")
