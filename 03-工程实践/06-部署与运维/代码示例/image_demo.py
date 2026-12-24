"""第 1 章第 3、4 节：容器镜像，层和构建缓存。用 mini_image.py 真的构建、运行：
1) 第一次构建：每条指令产生一层
2) 运行镜像：只能用到镜像里的东西
3) 改一行代码再构建：指令的顺序决定缓存能不能用上
4) 删掉的文件还在下面的层里
5) 同样的输入，在另一台机器（新的仓库）上构建出同一个镜像
所有文件都在临时目录里，运行完删除。"""
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import mini_image as mi

MAIN = '''import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "site"))
import numpy as np

VERSION = {v}
where = Path(np.__file__).relative_to(ROOT).as_posix()
print(f"应用第 {{VERSION}} 版，numpy {{np.__version__}} 来自 /{{where}}")
print("APP_MODE =", os.environ.get("APP_MODE"))
try:
    import torch
except ImportError:
    print("import torch 失败：镜像里没有它")
'''
GOOD = """
COPY requirements.txt /app/
RUN pip_install
COPY main.py /app/
ENV APP_MODE=prod
CMD main.py
"""
BAD = """
COPY . /app
RUN pip_install
ENV APP_MODE=prod
CMD main.py
"""
BIG1 = """
COPY main.py /app/
RUN fetch_data
RUN make_index
RUN clean_tmp
CMD main.py
"""
BIG2 = """
COPY main.py /app/
RUN fetch_index_clean
CMD main.py
"""


def pad(s, w):
    """按显示宽度补空格：汉字占两格。"""
    return s + " " * (w - sum(2 if ord(c) > 0x2E80 else 1 for c in s))


def show(log):
    for r in log:
        if r["kind"] == "元数据":
            print(f"   {r['line']:<30}（只改元数据）")
        else:
            print(f"   {r['line']:<30}{r['kind']}{r['secs']:7.2f} 秒"
                  f"{r['size'] / 1e6:9.2f} MB  {r['digest'][:12]}")


def total(img, store):
    return sum(len(store.get(d)) for d in img["layers"])


def main():
    out = {}
    tmp = Path(tempfile.mkdtemp())
    ctx = tmp / "ctx"
    ctx.mkdir()
    (ctx / "requirements.txt").write_text("numpy\n")
    (ctx / "main.py").write_text(MAIN.format(v=1), encoding="utf-8")
    store = mi.Store(tmp / "store")

    print("1) 第一次构建（先复制依赖清单、装依赖，再复制代码）")
    img, log = mi.build(GOOD, ctx, store)
    show(log)
    print(f"   镜像 {img['id'][:12]}：{len(img['layers'])} 层，"
          f"共 {total(img, store) / 1e6:.2f} MB")
    out["first"] = log

    print("\n2) 运行这个镜像")
    for line in mi.run(img, store).strip().splitlines():
        print("   " + line)

    print("\n3) 改一行代码再构建，两种指令顺序各做一次")
    rows = []

    def rebuild(name, bf, v):
        (ctx / "main.py").write_text(MAIN.format(v=v), encoding="utf-8")
        t0 = time.perf_counter()
        img, log = mi.build(bf, ctx, store)
        secs = time.perf_counter() - t0
        ran = [r["line"].split()[0] + " " + r["line"].split()[1]
               for r in log if r["kind"] == "执行"]
        redo = "、".join(ran) or "无"
        print(f"   {pad(name, 22)}{secs:6.2f} 秒  重新执行：{redo}")
        rows.append([name, secs, ran])
        return img

    rebuild("好的顺序，改代码后", GOOD, 2)
    rebuild("坏的顺序，第一次构建", BAD, 2)
    rebuild("坏的顺序，改代码后", BAD, 3)
    img = rebuild("好的顺序，再改一次", GOOD, 3)
    print("   坏的顺序先 COPY . 再装依赖：代码一变，COPY 的缓存键就变，"
          "\n   后面每一条的键都跟着变，依赖要重新装一遍")
    out["rebuild"] = rows

    print("\n4) 下载 30 MB 的原始数据、算出索引、再删掉原始数据")
    sizes = {}
    for name, bf in [("分三条 RUN", BIG1), ("合成一条 RUN", BIG2)]:
        im, log = mi.build(bf, ctx, store)
        layers = [f"{r['size'] / 1e6:.2f}" for r in log if "size" in r]
        sizes[name] = total(im, store)
        print(f"   {name}：各层 {' + '.join(layers)} MB，"
              f"镜像共 {sizes[name] / 1e6:.2f} MB")
    print("   分三条时，原始数据留在第 2 层里：后面的层只是把它“标记为删除”")
    out["big"] = sizes

    print("\n5) 换一个全新的仓库（相当于另一台机器），用同样的输入构建")
    store2 = mi.Store(tmp / "store2")
    img2, _ = mi.build(GOOD, ctx, store2)
    same = "相同" if img2["id"] == img["id"] else "不同"
    print(f"   原来的镜像 {img['id'][:12]}，新构建的 {img2['id'][:12]}：{same}")
    n = len(list((tmp / "store" / "layers").iterdir()))
    print(f"   第一个仓库里存了 {n} 个层，共 {store.size() / 1e6:.2f} MB；"
          f"相同的层只存一份")
    out["same"] = img2["id"] == img["id"]
    shutil.rmtree(tmp)
    if len(sys.argv) > 1:
        json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False)


if __name__ == "__main__":
    main()
