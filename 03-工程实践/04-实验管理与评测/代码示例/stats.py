"""从零写的几个统计工具：t 分布的分位数、均值的置信区间、自助法、
McNemar 检验。只用 math 和 numpy。"""
import math

import numpy as np


def t_pdf(x, df):
    c = (math.lgamma((df + 1) / 2) - math.lgamma(df / 2)
         - 0.5 * math.log(df * math.pi))
    return math.exp(c - (df + 1) / 2 * math.log1p(x * x / df))


def t_cdf(x, df, steps=2000):
    """数值积分（辛普森法）：P(T ≤ x)。"""
    a = abs(x)
    h = a / steps
    s = t_pdf(0, df) + t_pdf(a, df) + sum(
        (4 if i % 2 else 2) * t_pdf(i * h, df) for i in range(1, steps))
    half = s * h / 3
    return 0.5 + half if x >= 0 else 0.5 - half


def t_quantile(q, df):
    """二分查找 x，使 P(T ≤ x) = q。"""
    lo, hi = -50.0, 50.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if t_cdf(mid, df) < q else (lo, mid)
    return (lo + hi) / 2


def mean_ci(x, level=0.95):
    """k 次独立重复的平均值，和它的 t 区间。"""
    x = np.asarray(x, float)
    k = len(x)
    half = t_quantile(1 - (1 - level) / 2, k - 1) * x.std(ddof=1) / math.sqrt(k)
    return x.mean(), x.mean() - half, x.mean() + half


def binom_ci(correct, level=0.95):
    """一次运行的准确率，把测试集看成 n 次独立的对错：正态近似的区间。"""
    n, p = len(correct), float(np.mean(correct))
    z = 1.959964 if level == 0.95 else None
    se = math.sqrt(p * (1 - p) / n)
    return p, p - z * se, p + z * se, se


def bootstrap(stat, n, B=2000, seed=0):
    """把 n 个测试样本有放回地重抽 B 次，每次算一遍 stat(下标)。"""
    rng = np.random.default_rng(seed)
    return np.array([stat(rng.integers(0, n, n)) for _ in range(B)])


def percentile_ci(samples, level=0.95):
    a = (1 - level) / 2
    return float(np.quantile(samples, a)), float(np.quantile(samples, 1 - a))


def mcnemar_exact(b, c):
    """只看两个模型判断不一致的样本：b 个只有 A 对，c 个只有 B 对。
    如果两者一样好，b 应该服从 Bin(b + c, 1/2)。返回双侧 p 值。"""
    n, m = b + c, min(b, c)
    tail = sum(math.comb(n, k) for k in range(m + 1))
    return min(1.0, 2 * tail / 2 ** n)


def wilson(k, n, z=1.959964):
    """k/n 的 Wilson 区间：样本少、比例接近 0 或 1 时比正态近似可靠。"""
    if n == 0:
        return 0.0, 0.0, 1.0
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return p, c - h, c + h
