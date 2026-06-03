"""Frontier interpolation + paired statistics for the Pareto comparison."""
from __future__ import annotations
import numpy as np


def qps_at_recall(points, target_recall, rkey="recall@10", qkey="qps"):
    """Interpolate QPS at a target recall on the upper recall-vs-QPS PARETO ENVELOPE.

    Interpolating over raw points is biased: Pareto-dominated points (lower QPS at the same
    or lower recall, e.g. an over-large ef on the same operating curve) drag the estimate
    down. We first reduce to the upper-left envelope (for each recall, the best achievable
    QPS such that QPS is non-increasing in recall), then linearly interpolate on it. This is
    the standard ann-benchmarks "QPS at recall >= X" reading. Returns None if `target_recall`
    is outside the envelope's recall range.
    """
    pts = [(p[rkey], p[qkey]) for p in points if p.get(rkey) is not None]
    if not pts:
        return None
    # build upper envelope: scan from highest recall, keep points whose QPS exceeds all
    # higher-recall points (QPS strictly increases as recall drops along the frontier)
    env, best_q = [], -np.inf
    for r, q in sorted(pts, key=lambda x: x[0], reverse=True):
        if q > best_q:
            env.append((r, q)); best_q = q
    env.sort(key=lambda x: x[0])           # ascending recall
    rs = np.array([p[0] for p in env]); qs = np.array([p[1] for p in env])
    if target_recall < rs.min() or target_recall > rs.max():
        return None
    return float(np.interp(target_recall, rs, qs))


def best_qps_at_min_recall(points, min_recall, rkey="recall@10", qkey="qps"):
    """Highest QPS among operating points achieving recall >= min_recall."""
    cand = [p[qkey] for p in points if p.get(rkey, 0) >= min_recall]
    return max(cand) if cand else None


def paired_ttest(a, b):
    """Paired t-test on two arrays of per-seed (or per-query) values. Returns (t, p, mean_diff)."""
    from scipy import stats
    a = np.asarray(a, float); b = np.asarray(b, float)
    t, p = stats.ttest_rel(a, b)
    return float(t), float(p), float(np.mean(a - b))


def pareto_front(points, rkey="recall@10", qkey="qps"):
    """Return the points on the recall-vs-QPS upper-left Pareto frontier (maximize both)."""
    pts = sorted(points, key=lambda p: (p[rkey], p[qkey]), reverse=True)
    front, best_q = [], -np.inf
    # iterate from highest recall; keep a point if its qps beats all higher-recall points
    for p in sorted(points, key=lambda p: p[rkey], reverse=True):
        if p[qkey] > best_q:
            front.append(p); best_q = p[qkey]
    return front
