"""重复与近似重复：先找完全相同的，再用 MinHash + LSH 找“几乎一样”的，和逐对比较对照。
运行：python dedup_demo.py [结果.json]
"""
import collections
import hashlib
import json
import os
import sys
import time

import minhash

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    path = os.path.join(HERE, "data", "paragraphs.jsonl")
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    groups = collections.defaultdict(list)
    for r in rows:
        key = hashlib.sha1(minhash.normalize(r["text"]).encode("utf-8")).hexdigest()
        groups[key].append(r["id"])
    dups = [g for g in groups.values() if len(g) > 1]
    print(f"1) 完全相同（规范空白以后算哈希）：{len(dups)} 组，多出来的 {sum(len(g) - 1 for g in dups)} 条")

    docs = [r for r in rows if len(minhash.normalize(r["text"])) >= 20]
    seen, uniq = set(), []
    for r in docs:                                     # 完全相同的只留一条，再找近似重复
        t = minhash.normalize(r["text"])
        if t not in seen:
            seen.add(t)
            uniq.append(r)
    sets = [minhash.shingles(r["text"]) for r in uniq]
    n = len(uniq)
    print(f"\n2) 20 字以上、去掉完全相同的之后还有 {n} 段，两两比较要 {n * (n - 1) // 2} 对")
    t = time.perf_counter()
    truth = {}
    for i in range(n):
        for j in range(i + 1, n):
            jac = minhash.jaccard(sets[i], sets[j])
            if jac >= 0.5:
                truth[(i, j)] = jac
    t_brute = time.perf_counter() - t
    print(f"   逐对算 Jaccard：{t_brute:.1f} 秒，相似度 ≥ 0.5 的有 {len(truth)} 对")

    mh = minhash.MinHasher(num_perm=128)
    t = time.perf_counter()
    sigs = [mh.signature(s) for s in sets]
    t_sig = time.perf_counter() - t
    res = []
    print(f"\n3) MinHash 签名（128 个哈希函数）：{t_sig:.1f} 秒")
    for bands, rows_ in [(32, 4), (16, 8), (64, 2)]:
        t = time.perf_counter()
        cand = minhash.lsh_candidates(sigs, bands, rows_)
        found = {p for p in cand if minhash.jaccard(sets[p[0]], sets[p[1]]) >= 0.5}
        t_lsh = time.perf_counter() - t
        print(f"   b={bands:<2} r={rows_}：候选 {len(cand):>6} 对，核对后 ≥ 0.5 的 {len(found):>3} 对，"
              f"召回 {len(found) / len(truth):.0%}，{t_lsh:.2f} 秒")
        res.append({"b": bands, "r": rows_, "cand": len(cand), "found": len(found)})

    print("\n4) 找到的是些什么")
    pairs = sorted(((v, p) for p, v in truth.items()), reverse=True)
    eyebrow = [(v, p) for v, p in pairs if uniq[p[0]]["kind"] == uniq[p[1]]["kind"] == "eyebrow"]
    print(f"   {len(eyebrow)} 对是每章开头的“课程名 · 第 N 章”，例如：")
    v, (i, j) = eyebrow[0]
    print(f"     {v:.2f}  {minhash.normalize(uniq[i]['text'])}")
    print(f"           {minhash.normalize(uniq[j]['text'])}")
    print("   其余的：")
    show = []
    for v, (i, j) in pairs:
        if (v, (i, j)) in eyebrow:
            continue
        a, b = uniq[i], uniq[j]
        print(f"     {v:.2f}  {minhash.normalize(a['text'])}")
        print(f"           {minhash.normalize(b['text'])}")
        show.append({"j": round(v, 3), "a": a, "b": b})

    if len(sys.argv) > 1:
        hist = collections.Counter(round(v, 1) for v in truth.values())
        out = {"n": n, "pairs": n * (n - 1) // 2, "truth": len(truth), "brute": round(t_brute, 1),
               "sig": round(t_sig, 1), "lsh": res, "show": show, "hist": sorted(hist.items()),
               "truth_j": sorted(round(v, 3) for v in truth.values())}
        json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False)


if __name__ == "__main__":
    main()
