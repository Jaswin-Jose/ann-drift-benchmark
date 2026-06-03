"""Shared evaluation harness so every method is measured identically (fairness).

eval_point() runs one operating point: sets the method's tunable parameter, measures
single-thread QPS (primary) and optional multi-thread QPS, and computes recall@{1,10,100}
plus per-query recall@10 (for paired t-tests).
"""
from __future__ import annotations
import numpy as np
from metrics import measure_qps, recall_at_k, per_query_recall
from baselines import set_faiss_threads


def eval_point(method, param, ds, k=10, threads=1, repeats=3, multi_threads=None,
               param_name="param", extra=None):
    method.set_param(param)
    qres, ids = measure_qps(method.search, ds.queries, k, threads, repeats,
                            set_threads=set_faiss_threads)
    rec10 = recall_at_k(ids, ds.gt, 10)
    rec1 = recall_at_k(ids, ds.gt, 1)
    rec100 = recall_at_k(ids, ds.gt, 100) if ds.gt.shape[1] >= 100 and k >= 100 else None
    pq10 = per_query_recall(ids, ds.gt, 10)
    row = {
        "method": method.name,
        param_name: param,
        "recall@10": rec10,
        "recall@1": rec1,
        "qps": qres.qps,
        "latency_ms": qres.latency_ms_mean,
        "qps_threads": threads,
        "n_query": qres.n_query,
        "build_time_s": getattr(method, "build_time_s", None),
    }
    if rec100 is not None:
        row["recall@100"] = rec100
    if multi_threads:
        qmulti, _ = measure_qps(method.search, ds.queries, k, multi_threads, repeats,
                                set_threads=set_faiss_threads)
        row["qps_multi"] = qmulti.qps
        row["qps_multi_threads"] = multi_threads
        set_faiss_threads(threads)  # restore single-thread for next point
    if extra:
        row.update(extra)
    return row, pq10
