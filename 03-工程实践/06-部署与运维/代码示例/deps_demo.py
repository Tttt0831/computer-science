"""第 1 章第 1 节：你的代码不只是你的代码。
读当前 Python 环境里已安装的包的元数据（不联网、不安装任何东西）：
1) 直接依赖和传递依赖：从 torchvision 出发，顺着每个包声明的依赖往下找
2) 声明了但没有装的依赖：只在别的平台、别的 Python 版本或可选功能里才需要
3) 每个包占多大，和本站自己的代码比
4) 版本约束：谁要求了什么版本"""
import importlib.metadata as md
import json
import re
import sys
from pathlib import Path

SITE = Path(__file__).resolve().parents[3]          # computer science/


def norm(name):
    """包名不区分大小写，- _ . 视为相同（PEP 503）。"""
    return re.sub(r"[-_.]+", "-", name).lower()


def installed():
    return {norm(d.metadata["Name"]): d for d in md.distributions()}


def parse(req):
    """'pillow (!=8.3.*,>=5.3.0) ; extra == "x"'
    → ('pillow', '!=8.3.*,>=5.3.0', 'extra == "x"')"""
    req, _, marker = req.partition(";")
    m = re.match(r"\s*([A-Za-z0-9._-]+)\s*(?:\[[^\]]*\])?\s*\(?([^)]*)\)?", req)
    return norm(m.group(1)), m.group(2).strip(), marker.strip()


def walk(root, dists):
    """从 root 出发找出所有传递依赖。带 extra 的是可选功能，不跟；
    其余没装上的，是只在别的平台或 Python 版本才需要的。返回 (边, 没装的)。"""
    edges, missing, seen, todo = [], [], {root}, [root]
    while todo:
        name = todo.pop()
        for r in dists[name].requires or []:
            dep, spec, marker = parse(r)
            if "extra" in marker:
                continue
            if dep not in dists:
                missing.append((name, dep, marker))
                continue
            edges.append((name, dep, spec))
            if dep not in seen:
                seen.add(dep)
                todo.append(dep)
    return edges, missing, seen


def size(dist):
    return sum(f.size or 0 for f in dist.files or [])


def main():
    out = {}
    dists = installed()
    print(f"1) 这个环境里装了 {len(dists)} 个包。从 torchvision 出发：")
    edges, missing, seen = walk("torchvision", dists)
    for a, b, spec in sorted(edges):
        print(f"   {a:<12} → {b:<18} {spec or '（任何版本）'}")
    print(f"   torchvision 一个包，实际带进来 {len(seen)} 个"
          f"（含它自己），{len(edges)} 条依赖关系")
    out["edges"] = edges
    out["versions"] = {n: dists[n].version for n in seen}

    print("\n2) 有条件的依赖：装不装，要看环境和要不要可选功能")
    cond = [(n, *parse(r)) for n in sorted(seen) for r in dists[n].requires or []]
    for a, dep, spec, marker in cond:
        if marker and "extra" not in marker:
            got = "装了" if dep in dists else "没装"
            print(f"   {a} → {dep}：条件是 {marker}，这里{got}")
    n_extra = sum(1 for c in cond if "extra" in c[3])
    n_opt = len({c[1] for c in cond if "extra" in c[3]})
    print(f"   另有 {n_extra} 条依赖属于可选功能（extra），"
          f"涉及 {n_opt} 个包，都没装")
    out["missing"] = missing
    out["extra"] = [n_extra, n_opt]

    print("\n3) 每个包在磁盘上占多大")
    rows = sorted(((size(dists[n]), n, len(dists[n].files or [])) for n in seen),
                  reverse=True)
    for s, n, k in rows:
        print(f"   {n:<18}{dists[n].version:<16}{s / 1e6:9.1f} MB {k:7,} 个文件")
    total = sum(r[0] for r in rows)
    lib = sum(f.size or 0 for f in dists["torch"].files
              if f.parts[:2] == ("torch", "lib") and f.suffix == ".dll")
    if lib:
        print(f"   torch 里的动态库（torch/lib/*.dll，CUDA 等）"
              f"占 {lib / 1e9:.2f} GB")
        out["torch_lib"] = lib
    ours = [p for p in SITE.glob("0[1-3]-*/**/代码示例/*.py")]
    ours_bytes = sum(p.stat().st_size for p in ours)
    print(f"   合计 {total / 1e9:.2f} GB。本站三个系列的 {len(ours)} 个 .py 文件"
          f"一共 {ours_bytes / 1e6:.2f} MB，约是依赖的 1/{total / ours_bytes:,.0f}")
    out["sizes"] = [[n, s, k] for s, n, k in rows]
    out["ours"] = [len(ours), ours_bytes]

    print("\n4) 精确到一个版本的约束（==）：")
    for a, b, spec in edges:
        if spec.startswith("=="):
            print(f"   {a} {dists[a].version} 要求 {b}{spec}：换任何别的版本都不行")
    tv = dists["torch"].version
    print(f"   Python 本身：{sys.version.split()[0]}")
    local = tv.partition("+")[2]
    if local.startswith("cu"):
        print(f"   torch 的版本号 {tv} 末尾的 +{local} 是本地版本标签，"
              f"\n   表示这是对着 CUDA {local[2:-1]}.{local[-1]} 构建的那一份")
    if len(sys.argv) > 1:
        json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False)


if __name__ == "__main__":
    main()
