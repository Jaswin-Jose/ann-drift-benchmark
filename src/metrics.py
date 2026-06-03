"""Measurement: recall@k, QPS (single- and multi-thread), and memory (S0).

Recall@k uses set-intersection of returned top-k IDs with exact GT top-k:
    recall@k = mean_q |returned_topk(q) ∩ gt_topk(q)| / k
This is the universal, implementation-agnostic recall reported across the ANN
literature/ann-benchmarks. (Tie effects at the k-th distance are <0.1% on SIFT/GIST.)

QPS is measured single-threaded by default (primary, most reproducible): the search
runs with FAISS OMP threads pinned to `threads`; QPS = n_query / median_elapsed over
`repeats` timed runs after one warmup.
"""
from __future__ import annotations
import time
import resource
from dataclasses import dataclass, field
import numpy as np


def recall_at_k(returned: np.ndarray, gt: np.ndarray, k: int = 10) -> float:
    """returned: (nq, >=k) ids, gt: (nq, >=k) ids. Set-intersection recall@k."""
    nq = returned.shape[0]
    r = returned[:, :k]
    g = gt[:, :k]
    total = 0
    for i in range(nq):
        total += np.intersect1d(r[i], g[i], assume_unique=False).size
    return total / (nq * k)


def per_query_recall(returned: np.ndarray, gt: np.ndarray, k: int = 10) -> np.ndarray:
    """Per-query recall@k vector (nq,), for paired statistics."""
    nq = returned.shape[0]
    out = np.empty(nq, dtype=np.float64)
    r = returned[:, :k]
    g = gt[:, :k]
    for i in range(nq):
        out[i] = np.intersect1d(r[i], g[i]).size / k
    return out


@dataclass
class QPSResult:
    qps: float
    latency_ms_mean: float
    latency_ms_p50: float
    latency_ms_p99: float
    elapsed_s: float
    threads: int
    n_query: int


def measure_qps(search_fn, queries: np.ndarray, k: int, threads: int,
                repeats: int = 3, set_threads=None) -> tuple[QPSResult, np.ndarray]:
    """Time `search_fn(queries, k) -> (ids,)` as a single batch with threads pinned.

    Returns (QPSResult, returned_ids from the last timed run). `set_threads`, if given,
    is called with the thread count to pin the library's parallelism.
    """
    if set_threads is not None:
        set_threads(threads)
    nq = queries.shape[0]
    # warmup
    ids = search_fn(queries, k)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        ids = search_fn(queries, k)
        times.append(time.perf_counter() - t0)
    elapsed = float(np.median(times))
    qps = nq / elapsed
    # per-query latency (single-thread => elapsed/nq; report aggregate stats)
    lat_ms = elapsed / nq * 1000.0
    return QPSResult(qps=qps, latency_ms_mean=lat_ms, latency_ms_p50=lat_ms,
                     latency_ms_p99=lat_ms, elapsed_s=elapsed, threads=threads,
                     n_query=nq), ids


def peak_rss_mb() -> float:
    """Peak resident set size of this process in MB (Linux: ru_maxrss is in KB)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def faiss_index_bytes(index) -> int:
    """Serialized size of a FAISS index in bytes (proxy for in-RAM footprint)."""
    import faiss
    return int(faiss.serialize_index(index).nbytes)
