"""监控：读服务的请求日志，每 100 个请求算一次，和制品里的画像（测试集上的样子）比。
  PSI        各类预测的占比和基准差多少（群体稳定性指数），超过 0.25 报警
  最多的预测  占比最大的那一类和它的占比，帮助看出 PSI 为什么变大
  平均置信度  只看不报警：对没见过的内容，这个模型的置信度降得很少，靠它报警不可靠
  错误率      状态码不是 200 的占比，超过 1% 报警
  p99         服务端处理一个请求的耗时，超过 50 毫秒报警
不需要标签：用户不会告诉我们正确答案，但预测的分布变了，多半是输入变了。
运行：python monitor.py logs/requests.jsonl artifacts/<编号>"""
import json
import math
import os
import sys

WINDOW = 100
PSI_ALERT, ERR_ALERT, P99_ALERT = 0.25, 0.01, 50.0


def psi(p, q):
    """两个分布的 PSI = Σ (p - q) · ln(p / q)。两边都先加一点平滑，避免 0。"""
    keys = sorted(set(p) | set(q))
    a = [p.get(k, 0) + 1e-3 for k in keys]
    b = [q.get(k, 0) + 1e-3 for k in keys]
    sa, sb = sum(a), sum(b)
    a, b = [x / sa for x in a], [y / sb for y in b]
    return sum((x - y) * math.log(x / y) for x, y in zip(a, b))


def window_stats(recs):
    ok = [r for r in recs if r["status"] == 200]
    shares = {}
    for r in ok:
        shares[r["course"]] = shares.get(r["course"], 0) + 1 / len(ok)
    ms = sorted(r["ms"] for r in recs)
    return {"n": len(recs), "shares": shares,
            "conf": sum(r["confidence"] for r in ok) / len(ok),
            "top": max(shares.items(), key=lambda kv: kv[1]),
            "err": 1 - len(ok) / len(recs),
            "p99": ms[min(len(ms) - 1, int(0.99 * len(ms)))]}


def check(log_path, art_dir):
    with open(os.path.join(art_dir, "manifest.json"), encoding="utf-8") as f:
        prof = json.load(f)["profile"]
    with open(log_path, encoding="utf-8") as f:
        recs = [json.loads(line) for line in f]
    out = []
    for i in range(0, len(recs) - WINDOW + 1, WINDOW):
        s = window_stats(recs[i:i + WINDOW])
        s["psi"] = psi(s["shares"], prof["classes"])
        s["alerts"] = [name for name, bad in [("PSI", s["psi"] > PSI_ALERT),
                                              ("错误率", s["err"] > ERR_ALERT),
                                              ("p99", s["p99"] > P99_ALERT)] if bad]
        out.append(s)
    return prof, out


def short(course):
    return course.split("-")[0]


def pad(s, n):
    """按显示宽度补空格：一个汉字占两格。"""
    return s + " " * (n - sum(2 if ord(c) > 0x2E7F else 1 for c in s))


def main():
    prof, wins = check(sys.argv[1], sys.argv[2])
    top = max(prof["classes"].items(), key=lambda kv: kv[1])
    print(f"基准（测试集）：最多的预测 {short(top[0])} {top[1]:.0%}，"
          f"平均置信度 {prof['conf_mean']:.2f}")
    print("窗口    PSI  最多的预测        平均置信度  错误率  p99 毫秒  报警")
    for k, s in enumerate(wins, 1):
        name, share = s["top"]
        line = (f"{k:>4}  {s['psi']:>5.2f}  {pad(short(name), 12)}{share:>4.0%}  "
                f"{s['conf']:>10.2f}  {s['err']:>6.0%}  {s['p99']:>8.2f}  "
                + "、".join(s["alerts"]))
        print(line.rstrip())
    bad = [k for k, s in enumerate(wins, 1) if s["alerts"]]
    which = f"：第 {'、'.join(map(str, bad))} 个" if bad else ""
    print(f"{len(wins)} 个窗口里有 {len(bad)} 个报警{which}")


if __name__ == "__main__":
    main()
