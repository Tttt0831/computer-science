"""第 1 章第 2 节：虚拟环境与锁定版本。用一个虚构的小包索引演示：
1) 只看第一个约束、选最新版（旧版 pip 的做法）：装出一个互相冲突的环境
2) 回溯搜索：找到所有约束都满足的组合
3) 同一份需求文件，在不同的日子安装，得到不同的版本
4) 锁文件：记下确切的版本和哈希，以后哪天装都一样
5) 无解的需求：解析器应该说清楚是谁和谁冲突"""
import json
import sys

import resolver as rs

# 包名 → 版本 → (依赖, 发布日期)
INDEX = {
    "numlib":  {"1.4": ({}, "2025-11-03"), "1.5": ({}, "2026-02-17"),
                "2.0": ({}, "2026-06-09"), "2.1": ({}, "2026-09-22")},
    "trainer": {"1.2": ({"numlib": ">=1.4"}, "2025-12-01"),
                "1.3": ({"numlib": ">=2.0"}, "2026-07-14")},
    "plots":   {"3.0": ({"numlib": ">=1.5"}, "2026-03-05"),
                "3.1": ({"numlib": ">=1.5,<2.0", "fonts": ">=1.1"}, "2026-05-20")},
    "fonts":   {"1.0": ({}, "2025-10-01"), "1.1": ({}, "2026-04-02")},
    "datakit": {"0.9": ({"numlib": ">=1.4"}, "2026-01-12"),
                "1.0": ({"numlib": ">=2.0", "trainer": "<1.3"}, "2026-08-30")},
}
REQS = {"trainer": ">=1.2", "plots": ">=3.0", "datakit": ">=0.9"}


def show(chosen):
    return "  ".join(f"{n} {chosen[n]}" for n in sorted(chosen))


def main():
    out = {"index": INDEX, "reqs": REQS}
    print("需求文件：" + "，".join(f"{n}{s}" for n, s in REQS.items()))

    print("\n1) 每个包按第一次遇到的约束选最新版，之后不回头")
    chosen, conflicts = rs.naive(INDEX, REQS)
    print(f"   装上：{show(chosen)}")
    for who, name, spec, v in conflicts:
        print(f"   冲突：{who} 要求 {name}{spec}，装的却是 {name} {v}")
    out["naive"] = [chosen, conflicts]

    print("\n2) 回溯搜索")
    trace = []
    best, steps = rs.resolve(INDEX, REQS, trace=trace)
    for kind, name, v, who, spec in trace:
        verb = {"试": "试", "退回": "退回", "冲突": "冲突："}[kind]
        if kind == "冲突":
            print(f"   {verb}已选 {name} {v}，可 {who} 要求 {name}{spec}")
        else:
            print(f"   {verb} {name} {v}（{who} 要求 {name}{spec}）")
    print(f"   结果：{show(best)}（试了 {steps} 个版本）")
    out["trace"], out["best"] = trace, best

    print("\n3) 同一份需求文件，不同的日子安装")
    days = {}
    for day in ["2026-04-01", "2026-06-01", "2026-08-01", "2026-10-01"]:
        r, _ = rs.resolve(INDEX, REQS, date=day)
        days[day] = r
        print(f"   {day}：{show(r)}")
    out["days"] = days

    print("\n4) 4 月 1 日生成锁文件，10 月 1 日照着锁文件安装")
    locked = days["2026-04-01"]
    for line in rs.lock(INDEX, locked):
        print("   " + line)
    pinned = {n: "==" + v for n, v in locked.items()}
    again, _ = rs.resolve(INDEX, pinned, date="2026-10-01")
    same = "和 4 月 1 日完全相同" if again == locked else "不同"
    print(f"   10 月 1 日装出来：{show(again)}\n   {same}")

    print("\n5) 无解：再加一条 trainer>=1.3 和 plots>=3.1")
    bad = {**REQS, "trainer": ">=1.3", "plots": ">=3.1"}
    r, steps = rs.resolve(INDEX, bad)
    print(f"   试了 {steps} 个版本，没有解" if r is None else f"   {show(r)}")
    print("   各个包的各个版本对 numlib 的约束：")
    for who, spec in rs.why(INDEX, bad, "numlib"):
        print(f"     {who:<12} 要求 numlib{spec}")
    print("   trainer>=1.3 只能选 1.3，它要 numlib>=2.0；plots>=3.1 只能选 3.1，"
          "\n   它要 numlib<2.0：两条约束不可能同时满足")
    if len(sys.argv) > 1:
        json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False)


if __name__ == "__main__":
    main()
