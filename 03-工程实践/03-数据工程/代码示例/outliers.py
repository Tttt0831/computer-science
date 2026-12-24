"""异常值：在 FashionMNIST 训练集里找“不像同类”的图片。
每张图算一个简单的特征：墨迹比例（非零像素占多少）。比较三种判断异常的规则，
以及“全部图片一起算”和“每个类别分开算”的区别。
运行：python outliers.py [结果.json]
"""
import base64
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "..", "..", "..", "02-PyTorch入门到进阶", "data", "FashionMNIST", "raw")
NAMES = ["T恤", "裤子", "套衫", "连衣裙", "外套", "凉鞋", "衬衫", "运动鞋", "包", "短靴"]


def idx(name):
    data = open(os.path.join(RAW, name), "rb").read()
    return np.frombuffer(data, np.uint8, offset=4 + 4 * data[3])


def ljust(s, n):
    """按显示宽度左对齐：一个汉字占两格。"""
    return s + " " * (n - sum(2 if ord(c) > 0x2E7F else 1 for c in s))


def zscore(x):
    return (x - x.mean()) / x.std()


def robust_z(x):
    """用中位数和 MAD（离中位数的绝对偏差的中位数）代替均值和标准差。"""
    med = np.median(x)
    mad = np.median(np.abs(x - med)) * 1.4826   # 正态分布时，这样和标准差一致
    return (x - med) / mad


def iqr_flag(x):
    q1, q3 = np.percentile(x, [25, 75])
    return (x < q1 - 1.5 * (q3 - q1)) | (x > q3 + 1.5 * (q3 - q1))


def main():
    images = idx("train-images-idx3-ubyte").reshape(-1, 28, 28)
    labels = idx("train-labels-idx1-ubyte")
    ink = (images > 0).mean(axis=(1, 2))
    print(f"1) 墨迹比例：{len(ink)} 张图，平均 {ink.mean():.3f}，最小 {ink.min():.3f}，最大 {ink.max():.3f}")
    for c in range(10):
        v = ink[labels == c]
        print(f"   {c} {ljust(NAMES[c], 8)}中位数 {np.median(v):.3f}  范围 {v.min():.3f} – {v.max():.3f}")

    rules = {"z 分数 |z| > 3": np.abs(zscore(ink)) > 3,
             "稳健 z |z| > 3.5": np.abs(robust_z(ink)) > 3.5,
             "IQR 1.5 倍": iqr_flag(ink)}
    print("\n2) 全部图片放在一起判断")
    out = {"global": {}, "byclass": {}}
    for name, flag in rules.items():
        by = np.bincount(labels[flag], minlength=10)
        top = "，".join(f"{NAMES[c]} {by[c]}" for c in np.argsort(-by)[:3] if by[c])
        print(f"   {ljust(name, 18)}标出 {int(flag.sum())} 张" + (f"，最多的类别：{top}" if top else ""))
        out["global"][name] = by.tolist()

    print("\n3) 每个类别分开判断（稳健 z，|z| > 3.5）")
    flag = np.zeros(len(ink), bool)
    rz = np.zeros(len(ink))
    for c in range(10):
        m = labels == c
        rz[m] = robust_z(ink[m])
        flag[m] = np.abs(rz[m]) > 3.5
    by = np.bincount(labels[flag], minlength=10)
    print(f"   一共标出 {int(flag.sum())} 张")
    print("   " + "，".join(f"{NAMES[c]} {by[c]}" for c in range(5)))
    print("   " + "，".join(f"{NAMES[c]} {by[c]}" for c in range(5, 10)))
    out["byclass"] = by.tolist()

    order = np.argsort(-np.abs(rz))[:24]
    print("   偏离最远的几张：")
    for k in range(0, 6, 3):
        print("     " + "，".join(f"#{i} {NAMES[labels[i]]} z={rz[i]:+.1f}" for i in order[k:k + 3]))
    if len(sys.argv) > 1:
        hist = {str(c): np.histogram(ink[labels == c], bins=40, range=(0, 1))[0].tolist() for c in range(10)}
        per = []                     # 每个类别：中位数、MAD，以及偏离最远的 8 张
        for c in range(10):
            m = np.flatnonzero(labels == c)
            v = ink[m]
            med = float(np.median(v))
            top = m[np.argsort(-np.abs(rz[m]))[:8]]
            per.append({"med": med, "mad": float(np.median(np.abs(v - med)) * 1.4826),
                        "top": [{"i": int(i), "z": round(float(rz[i]), 2),
                                 "ink": round(float(ink[i]), 3),
                                 "px": base64.b64encode(images[i].tobytes()).decode()}
                                for i in top]})
        q1, q3 = np.percentile(ink, [25, 75])
        med = float(np.median(ink))
        out["gstats"] = {"mean": float(ink.mean()), "std": float(ink.std()), "med": med,
                         "mad": float(np.median(np.abs(ink - med)) * 1.4826),
                         "q1": float(q1), "q3": float(q3)}
        out.update({"hist": hist, "per": per})
        json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False)


if __name__ == "__main__":
    main()
