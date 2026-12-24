"""第 3 章：从零写的几种拟合。都只用最小二乘，不依赖 SciPy。"""
import numpy as np


def powerlaw(x, y):
    """y = a · x^k：取对数后是一条直线。返回 (a, k)。"""
    k, b = np.polyfit(np.log(x), np.log(y), 1)
    return float(np.exp(b)), float(k)


def powerlaw_offset(x, y, grid=4000):
    """y = E + A · x^(−α)：E 是规模再大也降不下去的部分。
    对每个候选的 E，log(y − E) 和 log x 是一条直线，用最小二乘求 A、α；
    在 0 到 min(y) 之间扫一遍 E，取误差最小的。返回 (E, A, α)。"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    best = None
    for E in np.linspace(0, y.min() * 0.999, grid):
        k, b = np.polyfit(np.log(x), np.log(y - E), 1)
        err = float(np.sum((E + np.exp(b) * x ** k - y) ** 2))
        if best is None or err < best[0]:
            best = (err, float(E), float(np.exp(b)), float(-k))
    return best[1:]


def vertex(logx, y):
    """拟合抛物线 y = a·t² + b·t + c（t = log x），返回最低点 (x*, y*)。"""
    a, b, c = np.polyfit(logx, y, 2)
    t = -b / (2 * a)
    return float(np.exp(t)), float(c - b * b / (4 * a))
