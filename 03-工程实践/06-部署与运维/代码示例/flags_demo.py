"""第 2 章第 4 节：特性开关。10 万个用户，三种分流方法：
1) 按用户编号的哈希分桶：从 1% 放到 5%、25%，先拿到的人一直拿着
2) 每个请求随机决定：同一个用户一会儿有、一会儿没有
3) 两个实验共用一个哈希、和各用各的盐：会不会总是同一批人
4) 关掉开关：下一个请求就生效，不需要重新发布"""
import hashlib
import json
import random
import sys


def bucket(user, salt):
    """把 (盐, 用户) 映射到 [0, 100) 上的一个固定位置。"""
    h = hashlib.sha256(f"{salt}:{user}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2 ** 64 * 100


class Flags:
    """开关表：名字 → 放量百分比。改表就生效，不用改代码、不用重新发布。"""

    def __init__(self):
        self.table = {}

    def set(self, name, percent):
        self.table[name] = percent

    def on(self, name, user):
        return bucket(user, name) < self.table.get(name, 0)


def main():
    out = {}
    users = [f"u{i:06d}" for i in range(100_000)]
    flags = Flags()

    print("1) 按哈希分桶，逐步放量")
    prev, rows = set(), []
    for pct in [1, 5, 25, 50, 100]:
        flags.set("new_ranker", pct)
        now = {u for u in users if flags.on("new_ranker", u)}
        kept = len(prev & now) / len(prev) if prev else 1
        rows.append([pct, len(now), kept])
        share = len(now) / len(users)
        print(f"   放量 {pct:>3}%：{len(now):>6} 人（{share:6.2%}），"
              f"上一步已经有的人里 {kept:.0%} 还有")
        prev = now
    out["ramp"] = rows

    print("\n2) 每个请求随机决定（放量 25%），每个用户发 10 个请求")
    rng = random.Random(0)
    mixed = 0
    for u in users:
        got = [rng.random() < 0.25 for _ in range(10)]
        mixed += 0 < sum(got) < 10
    print(f"   有 {mixed / len(users):.0%} 的用户一会儿看到新功能、一会儿看不到；"
          "按哈希分桶是 0%")
    out["mixed"] = mixed / len(users)

    print("\n3) 同时做两个实验，各放量 10%")
    same = [u for u in users if bucket(u, "") < 10]
    a = {u for u in users if bucket(u, "exp_a") < 10}
    b = {u for u in users if bucket(u, "exp_b") < 10}
    print(f"   两个实验都只用用户编号的哈希：A、B 是同一批 {len(same):,} 人")
    print(f"   各用各的盐（实验名）：两组都进的 {len(a & b):,} 人，"
          f"占 A 组的 {len(a & b) / len(a):.1%}（独立时应是 10%）")
    out["overlap"] = [len(same), len(a & b), len(a)]

    print("\n4) 发现新功能有问题，把开关关掉")
    flags.set("new_ranker", 0)
    left = sum(flags.on("new_ranker", u) for u in users)
    print(f"   下一个请求起，开着的用户数：{left}")
    if len(sys.argv) > 1:
        json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False)


if __name__ == "__main__":
    main()
