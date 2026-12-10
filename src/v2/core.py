"""v2 core: sliding-window drift stream, exact ground truth, and an *exact* routing-level
evaluator for partitioned (IVF-flat style) indexes.

Purpose
  With flat (exhaustively scanned) cells, recall@k at probe budget b is decided purely by routing:
  a true neighbour is found iff its cell is among the query's b nearest centroids. So instead of
  running searches over a coarse b grid we compute, for every query, the centroid-rank of the cell
  holding each true neighbour. That yields the full recall(b) curve for every integer b at once,
  and the matched-recall cost in *distance computations* (centroids compared + vectors scanned),
  which does not depend on machine load.

Inputs   base vectors (N,d) float32, queries (nq,d), a window length L and a step.
Outputs  helper classes/functions used by the experiment drivers in this directory.
"""
from __future__ import annotations
import os
import time
import numpy as np
import faiss

THREADS = int(os.environ.get("V2_THREADS", "32"))
faiss.omp_set_num_threads(THREADS)


def read_fbin(path, mmap=False):
    """Read a BigANN .fbin file -> (N,d) float32."""
    with open(path, "rb") as f:
        n, d = np.fromfile(f, dtype=np.int32, count=2)
    n, d = int(n), int(d)
    if mmap:
        return np.memmap(path, dtype=np.float32, mode="r", offset=8, shape=(n, d))
    with open(path, "rb") as f:
        f.seek(8)
        x = np.fromfile(f, dtype=np.float32, count=n * d).reshape(n, d)
    return np.ascontiguousarray(x)


class Stream:
    """Sliding window over an ordered base set: state i has live ids [i*step, i*step+L)."""

    def __init__(self, base, queries, L, step, name):
        self.base, self.queries, self.L, self.step, self.name = base, queries, int(L), int(step), name
        self.n_states = (base.shape[0] - self.L) // self.step + 1

    def live_range(self, i):
        return i * self.step, i * self.step + self.L

    def delta(self, i):
        """(insert_ids, delete_ids) taking state i-1 to state i."""
        lo, hi = self.live_range(i)
        return (np.arange(hi - self.step, hi, dtype=np.int64),
                np.arange(lo - self.step, lo, dtype=np.int64))

    def gt(self, i, k=10, cache_dir="results/v2_gt"):
        """Exact k-NN ids of every query over the live set of state i (cached on disk)."""
        os.makedirs(cache_dir, exist_ok=True)
        p = f"{cache_dir}/{self.name}_L{self.L}_s{self.step}_i{i:03d}_k{k}_q{self.queries.shape[0]}.npy"
        if os.path.exists(p):
            return np.load(p)
        lo, hi = self.live_range(i)
        idx = faiss.IndexFlatL2(self.base.shape[1])
        idx.add(np.ascontiguousarray(self.base[lo:hi]))
        _, loc = idx.search(np.ascontiguousarray(self.queries), k)
        g = (loc + lo).astype(np.int64)
        tmp = p + ".tmp.npy"
        np.save(tmp, g)
        os.replace(tmp, p)
        return g


def nearest(cent, x, bs=1 << 20):
    """Nearest centroid id for every row of x."""
    q = faiss.IndexFlatL2(cent.shape[1])
    q.add(np.ascontiguousarray(cent, dtype=np.float32))
    out = np.empty(x.shape[0], np.int32)
    for s in range(0, x.shape[0], bs):
        _, a = q.search(np.ascontiguousarray(x[s:s + bs], dtype=np.float32), 1)
        out[s:s + bs] = a[:, 0]
    return out


def kmeans(x, k, niter=10, seed=0, init=None):
    """k-means on x (faiss subsamples to 256 points/centroid). Returns (centroids, n_train_used)."""
    km = faiss.Kmeans(x.shape[1], int(k), niter=int(niter), seed=int(seed), verbose=False)
    n_used = min(x.shape[0], 256 * int(k))
    if init is not None:
        km.train(np.ascontiguousarray(x, dtype=np.float32),
                 init_centroids=np.ascontiguousarray(init, dtype=np.float32))
    else:
        km.train(np.ascontiguousarray(x, dtype=np.float32))
    return km.centroids.reshape(int(k), x.shape[1]).astype(np.float32).copy(), n_used


class Partition:
    """A flat partition of the live set: centroids + a per-id cell assignment (-1 = not live).

    Maintenance work is accounted in load-independent units:
      maint_dc   distance computations spent on maintenance (k-means, re-assignment)
      moved      vectors whose cell changed (posting-list rewrites)
    Insert routing (one nearest-centroid search per inserted vector) is paid by every method and is
    tracked separately in insert_dc.
    """

    def __init__(self, base, lo, hi, nlist, seed=0):
        self.base, self.d = base, base.shape[1]
        self.lo, self.hi = lo, hi
        self.assign = np.full(base.shape[0], -1, np.int32)
        self.maint_dc = 0.0
        self.moved = 0
        self.insert_dc = 0.0
        self.maint_s = 0.0
        self.cent, _ = kmeans(base[lo:hi], nlist, niter=10, seed=seed)
        self.assign[lo:hi] = nearest(self.cent, base[lo:hi])

    @property
    def nlist(self):
        return self.cent.shape[0]

    def live(self):
        return self.base[self.lo:self.hi]

    def live_assign(self):
        return self.assign[self.lo:self.hi]

    def sizes(self):
        return np.bincount(self.live_assign(), minlength=self.nlist).astype(np.int64)

    def advance(self, ins, dele):
        """Apply a window step: delete the oldest ids, route the new ids to their nearest centroid."""
        self.assign[dele] = -1
        self.assign[ins] = nearest(self.cent, self.base[ins])
        self.insert_dc += float(ins.size) * self.nlist
        self.lo, self.hi = int(dele[-1]) + 1, int(ins[-1]) + 1

    def maintain(self, step):
        """Override in subclasses. Default: static (no maintenance)."""


def evaluate(part, queries, gt, targets=(0.90, 0.95, 0.99), k=10):
    """Exact matched-recall cost of a flat partition.

    Returns per target recall: b_needed (smallest uniform probe budget reaching the target),
    scan (mean vectors scanned per query at that budget) and dc = nlist + scan (mean distance
    computations per query). Also returns the rank-displacement summary of the true neighbours.
    """
    nl = part.nlist
    cq = faiss.IndexFlatL2(part.d)
    cq.add(np.ascontiguousarray(part.cent))
    _, order = cq.search(np.ascontiguousarray(queries), nl)          # (nq, nl) cells by distance
    nq = queries.shape[0]
    rank = np.empty((nq, nl), np.int32)
    rank[np.arange(nq)[:, None], order] = np.arange(nl, dtype=np.int32)[None, :]
    gcell = part.assign[gt[:, :k]]                                    # (nq,k) cell of each true NN
    assert (gcell >= 0).all(), "ground-truth neighbour is not live in the partition"
    grank = rank[np.arange(nq)[:, None], gcell]                       # (nq,k) centroid-rank
    hist = np.bincount(grank.reshape(-1), minlength=nl)
    recall_at = np.cumsum(hist) / float(nq * k)                       # recall_at[b-1] = recall(b)
    sizes = part.sizes()
    cum_scan = np.cumsum(sizes[order], axis=1).mean(0)                # mean vectors scanned at b
    out = {"nlist": int(nl), "size_max": int(sizes.max()), "size_cv": float(sizes.std() / sizes.mean()),
           "rank_mean": float(grank.mean()), "rank_p90": float(np.percentile(grank, 90)),
           "rank_p99": float(np.percentile(grank, 99))}
    for t in targets:
        b = int(np.searchsorted(recall_at, t - 1e-12) + 1)
        b = min(b, nl)
        out[f"b@{t}"] = b
        out[f"scan@{t}"] = float(cum_scan[b - 1])
        out[f"dc@{t}"] = float(cum_scan[b - 1] + nl)
    return out


class Timer:
    def __init__(self, part):
        self.part = part

    def __enter__(self):
        self.t0 = time.perf_counter()

    def __exit__(self, *a):
        self.part.maint_s += time.perf_counter() - self.t0
