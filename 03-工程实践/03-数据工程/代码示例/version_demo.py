"""数据版本：给清洗后的数据做两个版本，比较、切换，看存储里实际存了什么。
在一个临时目录里进行，不改动 data/ 下的文件。
运行：python version_demo.py [结果.json]
"""
import json
import os
import shutil
import sys
import tempfile

import clean
import data_version as dv

HERE = os.path.dirname(os.path.abspath(__file__))


def show(files):
    for rel, info in files.items():
        print(f"   {rel:<28}{info['size']:>9,} 字节  {info['sha256'][:12]}")


def reclean(src, dst_dir, min_len):
    """用不同的“最短字数”重新清洗一遍，写到 dst_dir。"""
    rows = [json.loads(line) for line in open(src, encoding="utf-8")]
    log = [["原始数据", len(rows), 0]]
    for name, fn in clean.STEPS:
        if fn is clean.step_short:
            rows = clean.step_short(rows, min_len)
        else:
            rows = fn(rows)
        log.append([name, len(rows), 0])
    out = os.path.join(dst_dir, "paragraphs-clean.jsonl")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(dst_dir, "clean-log.json"), "w", encoding="utf-8") as f:
        json.dump(log, f, ensure_ascii=False)


def ids(path):
    return {json.loads(line)["id"] for line in open(path, encoding="utf-8")}


def main():
    tmp = tempfile.mkdtemp(prefix="dv-")
    work, store = os.path.join(tmp, "data"), dv.Store(os.path.join(tmp, "store"))
    os.makedirs(work)
    for name in ["paragraphs-clean.jsonl", "clean-log.json", "DATACARD.md"]:
        shutil.copyfile(os.path.join(HERE, "data", name), os.path.join(work, name))

    v1, new = store.commit(work, "最短 8 个字")
    files1 = store.load(v1)["files"]
    print(f"1) 第一个版本 {v1}（最短 8 个字），存入 {new} 个文件")
    show(files1)
    size = os.path.getsize(os.path.join(tmp, "store", "versions", v1 + ".json"))
    print(f"   清单文件 versions/{v1}.json 只有 {size} 字节，进 git 的就是它")

    reclean(os.path.join(HERE, "data", "paragraphs.jsonl"), work, 20)
    v2, new = store.commit(work, "最短 20 个字")
    files2 = store.load(v2)["files"]
    print(f"\n2) 改成最短 20 个字重新清洗，第二个版本 {v2}，存入 {new} 个新文件")
    show(files2)
    added, removed, changed = dv.diff(files1, files2)
    print(f"   和 {v1} 比：新增 {len(added)} 个，删除 {len(removed)} 个，"
          f"变了 {len(changed)} 个")
    print(f"   变了的：{'、'.join(changed)}")
    a = ids(os.path.join(HERE, "data", "paragraphs-clean.jsonl"))
    b = ids(os.path.join(work, "paragraphs-clean.jsonl"))
    print(f"   逐行比：{v2} 少了 {len(a - b)} 段，多了 {len(b - a)} 段")

    fetched = store.checkout(v1, work)
    back = dv.version_id(dv.snapshot(work))
    print(f"\n3) 切回 {v1}：取回 {fetched} 个文件，"
          f"重新算出的版本号是 {back}，{'一致' if back == v1 else '不一致'}")

    objs = os.path.join(tmp, "store", "objects")
    stored = sum(os.path.getsize(os.path.join(d, f))
                 for d, _, fs in os.walk(objs) for f in fs)
    count = sum(len(fs) for _, _, fs in os.walk(objs))
    print(f"\n4) 存储里一共 {count} 个对象，{stored / 1e6:.2f} MB")
    print("   DATACARD.md 两个版本内容相同，只存了一份；")
    gone = len(a - b)
    print(f"   paragraphs-clean.jsonl 只少了 {gone} 段（{gone / len(a):.1%}），"
          f"整个文件还是又存了一份")

    p = os.path.join(work, "DATACARD.md")
    text = open(p, "rb").read()
    open(p, "wb").write(text.replace(b"\n", b"\r\n"))
    after = dv.snapshot(work)
    print(f"\n5) 把 DATACARD.md 的换行改成 Windows 的 \\r\\n（打开看完全一样）")
    print(f"   哈希 {files1['DATACARD.md']['sha256'][:12]} → "
          f"{after['DATACARD.md']['sha256'][:12]}，"
          f"版本号 {v1} → {dv.version_id(after)}")
    shutil.rmtree(tmp)
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w", encoding="utf-8") as f:
            json.dump({"v1": v1, "v2": v2, "files1": files1, "files2": files2,
                       "crlf": {"id": dv.version_id(after), "files": after},
                       "gone": gone}, f, ensure_ascii=False)


if __name__ == "__main__":
    main()
