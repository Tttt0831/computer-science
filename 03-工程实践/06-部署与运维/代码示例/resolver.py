"""第 1 章：从零写的依赖解析器。
包索引是一个字典：包名 → 版本 → (依赖, 发布日期)。依赖写成 {"包名": "约束"}，
约束是逗号分隔的 >=、<=、>、<、==、!= 条件，例如 ">=1.5,<2.0"。"""
import hashlib
import operator

OPS = {">=": operator.ge, "<=": operator.le, "==": operator.eq,
       "!=": operator.ne, ">": operator.gt, "<": operator.lt}


def ver(s):
    """'2.10' → (2, 10)：按数字比较，所以 2.10 比 2.9 新。"""
    return tuple(int(x) for x in s.split("."))


def ok(v, spec):
    """版本 v 是否满足约束 spec。"""
    for cond in filter(None, (c.strip() for c in spec.split(","))):
        op = next(o for o in OPS if cond.startswith(o))
        if not OPS[op](ver(v), ver(cond[len(op):])):
            return False
    return True


def candidates(index, name, date=None):
    """某个包在 date 那天已经发布的所有版本，新的在前。"""
    vs = [v for v, (_, d) in index[name].items() if date is None or d <= date]
    return sorted(vs, key=ver, reverse=True)


def naive(index, reqs, date=None):
    """旧版 pip（2020 年以前）的做法：每个包按第一次遇到的约束选最新版，
    之后遇到的约束只检查、不回头。返回 (选择, 被忽略的冲突)。"""
    chosen, conflicts, todo = {}, [], [("项目", n, s) for n, s in reqs.items()]
    while todo:
        who, name, spec = todo.pop(0)
        if name in chosen:
            if not ok(chosen[name], spec):
                conflicts.append((who, name, spec, chosen[name]))
            continue
        v = next(v for v in candidates(index, name, date) if ok(v, spec))
        chosen[name] = v
        todo += [(f"{name} {v}", n, s) for n, s in index[name][v][0].items()]
    return chosen, conflicts


def resolve(index, reqs, date=None, trace=None):
    """回溯搜索（深度优先）：依次处理待满足的约束；遇到还没选的包，从新到旧
    试每个满足所有已知约束的版本，先处理它自己的依赖，走不通就换下一个。
    返回选择（字典），无解时返回 None。trace 是列表时记下每一步。"""
    steps = [0]

    def go(chosen, cons, todo):
        if not todo:
            return chosen
        who, name, spec = todo[0]
        cons = {**cons, name: cons.get(name, []) + [(who, spec)]}
        if name in chosen:                       # 已经选了：只检查
            if ok(chosen[name], spec):
                return go(chosen, cons, todo[1:])
            if trace is not None:
                trace.append(("冲突", name, chosen[name], who, spec))
            return None
        for v in candidates(index, name, date):
            if not all(ok(v, s) for _, s in cons[name]):
                continue
            steps[0] += 1
            if trace is not None:
                trace.append(("试", name, v, who, spec))
            deps = [(f"{name} {v}", n, s) for n, s in index[name][v][0].items()]
            r = go({**chosen, name: v}, cons, deps + todo[1:])
            if r is not None:
                return r
            if trace is not None:
                trace.append(("退回", name, v, who, spec))
        return None

    res = go({}, {}, [("项目", n, s) for n, s in reqs.items()])
    return res, steps[0]


def why(index, reqs, name, date=None):
    """无解时的解释：列出所有可能被选中的版本对 name 提出的约束。"""
    out = []
    for pkg, vs in index.items():
        for v in candidates(index, pkg, date):
            if name in index[pkg][v][0]:
                out.append((f"{pkg} {v}", index[pkg][v][0][name]))
    return out


def lock(index, chosen):
    """锁文件：每个包的确切版本和包文件的哈希。这里没有真的包文件，
    用“包名-版本”这串字节代替文件内容来算哈希。"""
    lines = []
    for name in sorted(chosen):
        v = chosen[name]
        h = hashlib.sha256(f"{name}-{v}.whl".encode()).hexdigest()
        lines.append(f"{name}=={v} --hash=sha256:{h[:16]}…")
    return lines
