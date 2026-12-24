"""第 3 章第 3、6 节：SLO、错误预算和告警。
模拟一个服务 30 天的运行记录，每分钟一个点：请求数（白天多、夜里少）和失败数。
这 30 天里出过四次事，另外还有一些一两分钟就自己好了的小尖峰：
  A 第 5 天   完全不可用 20 分钟
  B 第 12 天  一部分实例坏了，失败率 0.4%，持续 3 天才被修好
  C 第 20 天  失败率 5%，持续 2 小时
  D 第 26 天  失败率 1.5%，持续 30 分钟
1) 几个 9 意味着什么
2) SLO 99.9%：30 天的错误预算，每次事故花掉多少
3) 燃烧率：花预算的速度
4) 四条告警规则：响了几次、几次是真的、每次事故多久才发现
数据是模拟的（种子固定），规则和算法和真实系统里一样。"""
import json
import sys

import numpy as np

DAYS, SLO = 30, 0.999
M = DAYS * 1440
# 每次事故：从第几分钟开始、持续几分钟、失败率
INCIDENTS = {"A": (5 * 1440 + 600, 20, 1.0),
             "B": (12 * 1440 + 900, 3 * 1440, 0.004),
             "C": (20 * 1440 + 200, 120, 0.05),
             "D": (26 * 1440 + 1100, 30, 0.015)}


def simulate(seed=0):
    rng = np.random.default_rng(seed)
    m = np.arange(M)
    rate = 6000 * (1 + 0.6 * np.sin(2 * np.pi * (m / 1440 - 0.375)))
    req = rng.poisson(rate)
    p = np.full(M, 0.0001)                                # 平时偶发的失败
    for start, dur, fr in INCIDENTS.values():
        p[start:start + dur] = fr
    calm = np.ones(M, bool)                                # 离事故至少 3 小时的时刻
    for start, dur, _ in INCIDENTS.values():
        calm[max(0, start - 180):start + dur + 180] = False
    spikes = rng.choice(np.flatnonzero(calm), 12, replace=False)   # 小尖峰
    for s in spikes:
        p[s:s + rng.integers(1, 4)] = rng.uniform(0.02, 0.06)
    fail = rng.binomial(req, p)
    return req, fail, sorted(int(s) for s in spikes)


def window_rate(req, fail, w):
    """以每一分钟结尾、长 w 分钟的窗口里的失败率。"""
    cr, cf = np.cumsum(np.r_[0, req]), np.cumsum(np.r_[0, fail])
    i = np.arange(1, M + 1)
    lo = np.maximum(i - w, 0)
    return (cf[i] - cf[lo]) / np.maximum(cr[i] - cr[lo], 1)


def episodes(mask):
    """把连续为真的分钟合并成一次告警：[开始, 结束)。"""
    d = np.diff(np.r_[0, mask.astype(int), 0])
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return list(zip(starts.tolist(), ends.tolist()))


def fmt_min(x):
    x = int(x)
    parts = [(x // 1440, "天"), (x % 1440 // 60, "小时"), (x % 60, "分钟")]
    return " ".join(f"{v} {u}" for v, u in parts if v) or "0 分钟"


def main():
    out = {}
    print("1) 几个 9")
    print("   可用性    30 天可以坏多久    每周      每天")
    nines = []
    for a in [0.99, 0.995, 0.999, 0.9995, 0.9999]:
        bad = 1 - a
        row = [a, bad * 30 * 1440, bad * 7 * 1440, bad * 1440]
        nines.append(row)
        print(f"   {a * 100:<7g}%  {row[1]:9.1f} 分钟   {row[2]:6.1f} 分钟"
              f"  {row[3] * 60:5.0f} 秒")
    out["nines"] = nines

    req, fail, spikes = simulate()
    budget = (1 - SLO) * req.sum()
    print(f"\n2) SLO {SLO:.1%}：30 天共 {req.sum():,} 个请求，"
          f"错误预算 = 0.1% = {budget:,.0f} 个失败")
    spent = {}
    for k, (s, d, fr) in INCIDENTS.items():
        spent[k] = int(fail[s:s + d].sum())
        print(f"   事故 {k}（{fmt_min(d)}，失败率 {fr:.1%}）"
              f"花掉 {spent[k]:7,} 个，占预算 {spent[k] / budget:5.1%}")
    mask = np.ones(M, bool)
    for s, d, _ in INCIDENTS.values():
        mask[s:s + d] = False
    spent["平时和小尖峰"] = int(fail[mask].sum())
    print(f"   平时的偶发失败和小尖峰     花掉 {spent['平时和小尖峰']:7,} 个，"
          f"占预算 {spent['平时和小尖峰'] / budget:5.1%}")
    left = budget - fail.sum()
    print(f"   30 天结束时预算{'还剩' if left >= 0 else '超支'} "
          f"{abs(left) / budget:.0%}；实际可用性 {1 - fail.sum() / req.sum():.4%}")
    hourly_req = req.reshape(-1, 60).sum(1)
    hourly_fail = fail.reshape(-1, 60).sum(1)
    remaining = 1 - np.cumsum(hourly_fail) / budget
    out["budget"] = {"total": int(req.sum()), "budget": budget, "spent": spent,
                     "remaining": remaining.round(4).tolist(),
                     "hourly_rate": (hourly_fail / hourly_req).round(5).tolist()}
    print("   按事故 B 那样，失败率只有 0.4%，看着不高，三天就花掉了四成预算")

    print("\n3) 燃烧率 = 失败率 / 0.1%：按这个速度，多久把 30 天的预算花光")
    for k, (s, d, fr) in INCIDENTS.items():
        br = fr / (1 - SLO)
        print(f"   事故 {k}：燃烧率 {br:6.0f}，{fmt_min(int(30 * 1440 / br))}花光")

    w = {k: window_rate(req, fail, v) for k, v in
         {"5m": 5, "30m": 30, "1h": 60, "6h": 360, "3d": 3 * 1440}.items()}
    e = 1 - SLO
    rules = {
        "5 分钟失败率 > 0.1%": w["5m"] > e,
        "1 小时失败率 > 0.1%": w["1h"] > e,
        "5 分钟失败率 > 1%": w["5m"] > 0.01,
        "多窗口燃烧率（呼人）": ((w["1h"] > 14.4 * e) & (w["5m"] > 14.4 * e)) |
                               ((w["6h"] > 6 * e) & (w["30m"] > 6 * e)),
        "多窗口燃烧率（工单）": (w["3d"] > 1 * e) & (w["6h"] > 1 * e),
    }
    print("\n4) 告警规则：响了几次、几次是真的、多久才发现")
    res = {}
    for name, mk in rules.items():
        eps = episodes(mk)
        delay, used, false, on = {}, {}, 0, 0
        for a, b in eps:
            on += b - a
            match = [k for k, (s, d, _) in INCIDENTS.items()
                     if a < s + d + 60 and b > s]
            false += not match
            for k in match:
                if k not in delay:
                    s = INCIDENTS[k][0]
                    delay[k] = max(0, a - s) + 1          # 出事后第几分钟告警
                    used[k] = int(fail[s:max(a + 1, s)].sum()) / budget
        print(f"   {name}：响了 {len(eps)} 次，误报 {false} 次，"
              f"累计响了 {fmt_min(on)}")
        items = [f"{k} 第 {fmt_min(delay[k])}（已花 {used[k]:.1%}）"
                 for k in sorted(delay)]
        missed = [k for k in INCIDENTS if k not in delay]
        if missed:
            items.append(f"{'、'.join(missed)} 没有告警")
        for i in range(0, len(items), 2):
            print("      " + "    ".join(items[i:i + 2]))
        res[name] = {"episodes": eps, "false": false, "delay": delay,
                     "used": used, "on": on}
    print("   “第几分钟”从出事那一分钟算起；"
          "“已花”是告警那一刻这次事故已经花掉的预算"
          "\n   呼人：半夜也要有人立刻处理；工单：上班时间处理就行")
    out["rules"] = res
    out["incidents"] = INCIDENTS
    out["spikes"] = spikes
    if len(sys.argv) > 1:
        json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False)


if __name__ == "__main__":
    main()
