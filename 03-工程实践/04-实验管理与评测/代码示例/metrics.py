"""从零写的评测指标，只用 numpy。
约定：y 是真实标签，s 是分数（越大越像正类），p 是概率。"""
import numpy as np


# ---------- 二分类：混淆矩阵与由它算出的指标 ----------

def confusion(y, pred):
    """返回 (TP, FP, FN, TN)。y 和 pred 都是 0/1。"""
    y, pred = np.asarray(y, bool), np.asarray(pred, bool)
    return (int((y & pred).sum()), int((~y & pred).sum()),
            int((y & ~pred).sum()), int((~y & ~pred).sum()))


def prf(tp, fp, fn, tn=0):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f1


# ---------- 扫过所有阈值：ROC 曲线和 PR 曲线 ----------

def sweep(y, s):
    """把分数从高到低排，阈值依次放在每个不同的分数上。
    返回每个阈值下的 (阈值, TP, FP)；阈值 = 分数 ≥ 它就判为正类。"""
    y = np.asarray(y, bool)
    order = np.argsort(-s, kind="stable")
    s, y = s[order], y[order]
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]   # 相同分数只取最后一个
    return s[last], np.cumsum(y)[last], np.cumsum(~y)[last]


def roc(y, s):
    _, tp, fp = sweep(y, s)
    P, N = int(np.sum(y)), len(y) - int(np.sum(y))
    return np.r_[0, fp / N], np.r_[0, tp / P]          # FPR, TPR


def pr(y, s):
    _, tp, fp = sweep(y, s)
    P = int(np.sum(y))
    return tp / P, tp / (tp + fp)                       # recall, precision


def auc(x, y):
    """梯形法求曲线下面积。"""
    return float(np.sum(np.diff(x) * (y[1:] + y[:-1]) / 2))


def average_precision(y, s):
    """AP：每找回一个正样本时的精确率的平均值（PR 曲线下面积的常用算法）。"""
    rec, prec = pr(y, s)
    return float(np.sum(np.diff(np.r_[0, rec]) * prec))


# ---------- 概率与校准 ----------

def softmax(S, T=1.0):
    Z = S / T
    Z = Z - Z.max(1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(1, keepdims=True)


def nll(S, y, T=1.0):
    """平均负对数似然：真实类别分到的概率越小，罚得越重。"""
    Z = S / T
    Z = Z - Z.max(1, keepdims=True)
    logp = Z - np.log(np.exp(Z).sum(1, keepdims=True))
    return float(-logp[np.arange(len(y)), y].mean())


def fit_temperature(S, y):
    """找一个温度 T，让 softmax(S / T) 在这批数据上的负对数似然最小。
    先在对数网格上粗找，再在最好的点附近细找。"""
    grid = np.exp(np.linspace(np.log(0.1), np.log(1000), 200))
    T = grid[np.argmin([nll(S, y, t) for t in grid])]
    fine = np.exp(np.linspace(np.log(T / 1.1), np.log(T * 1.1), 200))
    return float(fine[np.argmin([nll(S, y, t) for t in fine])])


def reliability(conf, correct, bins=10):
    """把置信度切成等宽的桶，每桶的 (段数, 平均置信度, 准确率)。"""
    edges = np.linspace(0, 1, bins + 1)
    b = np.clip(np.digitize(conf, edges[1:-1]), 0, bins - 1)
    out = []
    for i in range(bins):
        m = b == i
        n = int(m.sum())
        out.append((n, float(conf[m].mean()) if n else 0.0,
                    float(correct[m].mean()) if n else 0.0))
    return out


def ece(conf, correct, bins=10):
    """期望校准误差：各桶 |准确率 − 平均置信度| 按段数加权平均。"""
    rel = reliability(conf, correct, bins)
    N = len(conf)
    return float(sum(n / N * abs(acc - c) for n, c, acc in rel))


# ---------- 多分类 ----------

def confusion_matrix(y, pred, C):
    M = np.zeros((C, C), dtype=np.int64)
    np.add.at(M, (y, pred), 1)
    return M                                            # 行 = 真实，列 = 预测


def per_class(M):
    """每一类当正类、其余当负类，算 P/R/F1。返回 (P, R, F1, 支持数) 四个数组。"""
    tp = np.diag(M).astype(float)
    pred_n, true_n = M.sum(0), M.sum(1)
    P = np.divide(tp, pred_n, out=np.zeros_like(tp), where=pred_n > 0)
    R = np.divide(tp, true_n, out=np.zeros_like(tp), where=true_n > 0)
    F = np.divide(2 * P * R, P + R, out=np.zeros_like(tp), where=P + R > 0)
    return P, R, F, true_n


def averages(M):
    """三种平均：宏平均（每类一样重）、加权平均（按支持数）、
    微平均（先把各类的 TP/FP/FN 加起来再算；单标签时就等于准确率）。"""
    P, R, F, n = per_class(M)
    tp = np.trace(M)
    micro = tp / M.sum()
    return {"macro": (P.mean(), R.mean(), F.mean()),
            "weighted": tuple(float(np.sum(v * n) / n.sum()) for v in (P, R, F)),
            "micro": (micro, micro, micro)}
