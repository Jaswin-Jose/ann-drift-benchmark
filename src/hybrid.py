"""Static hybrid index (S2-S4): k-means router + per-leaf HNSW graphs.

S2  Routing tree  — data-adaptive k-means partition (NOT axis-aligned; Card 12 / R4).
                    A single-level k-means quantizer with nlist = ceil(n_base/leaf_size)
                    centroids; routing = exact top-b centroid search (FAISS IndexFlatL2).
S3  Per-leaf HNSW — each base vector is hard-assigned to its nearest centroid; every
                    non-empty leaf gets its own IndexHNSWFlat. Leaves built in parallel
                    (ELPIS approach) via a thread pool with FAISS OMP pinned to 1.
S4  Query path    — route each query to its top-b leaves; batch-search each leaf's graph
                    (efSearch=ef) for k candidates; merge the b*k candidates per query and
                    keep the global top-k by true L2 distance.

The merge is fully vectorised (one lexsort), so the only Python-level loop in the query
path is over the set of leaves actually probed (one FAISS batch search each).
"""
from __future__ import annotations
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import faiss


class Hybrid:
    name = "hybrid"

    def __init__(self, leaf_size=2000, leaf_M=16, leaf_efConstruction=200,
                 kmeans_iter=25, router_sample=256000, seed=0):
        self.leaf_size = leaf_size
        self.leaf_M = leaf_M
        self.leaf_efC = leaf_efConstruction
        self.kmeans_iter = kmeans_iter
        self.router_sample = router_sample
        self.seed = seed
        # query params
        self.ef = 64
        self.b = 8
        # built artifacts
        self.nlist = None
        self.router = None            # IndexFlatL2 over centroids
        self.leaves = []              # list[IndexHNSWFlat | None]
        self.leaf_global_ids = []     # list[np.ndarray(local->global)]
        self.build_time_s = 0.0
        self.build_router_s = 0.0
        self.build_assign_s = 0.0
        self.build_leaves_s = 0.0
        self.d = None

    # ---------- S2: routing tree ----------
    def _train_router(self, base, build_threads):
        faiss.omp_set_num_threads(build_threads)
        d = base.shape[1]
        self.d = d
        self.nlist = max(1, int(np.ceil(base.shape[0] / self.leaf_size)))
        rng = np.random.default_rng(self.seed)
        n = base.shape[0]
        if self.router_sample and self.router_sample < n:
            sel = rng.choice(n, size=self.router_sample, replace=False)
            train = np.ascontiguousarray(base[sel])
        else:
            train = base
        km = faiss.Kmeans(d, self.nlist, niter=self.kmeans_iter, verbose=False,
                          seed=int(self.seed), max_points_per_centroid=10_000_000)
        km.train(train)
        centroids = km.centroids.reshape(self.nlist, d)
        router = faiss.IndexFlatL2(d)
        router.add(np.ascontiguousarray(centroids, dtype=np.float32))
        self.router = router

    # ---------- S3: assign + per-leaf HNSW ----------
    def _assign(self, base, build_threads):
        faiss.omp_set_num_threads(build_threads)
        _, assign = self.router.search(base, 1)   # nearest centroid per base vector
        return assign.reshape(-1)

    def _build_leaves(self, base, assign, build_threads):
        nlist, d = self.nlist, self.d
        # group base ids by leaf
        order = np.argsort(assign, kind="stable")
        assign_sorted = assign[order]
        bounds = np.searchsorted(assign_sorted, np.arange(nlist + 1))
        members = [order[bounds[l]:bounds[l + 1]] for l in range(nlist)]
        self.leaf_global_ids = [m.astype(np.int64) for m in members]
        self.leaves = [None] * nlist

        def build_one(l):
            ids = members[l]
            if ids.size == 0:
                return l, None
            faiss.omp_set_num_threads(1)   # parallelism is across leaves
            idx = faiss.IndexHNSWFlat(d, self.leaf_M, faiss.METRIC_L2)
            idx.hnsw.efConstruction = self.leaf_efC
            idx.add(np.ascontiguousarray(base[ids]))
            return l, idx

        with ThreadPoolExecutor(max_workers=build_threads) as ex:
            for l, idx in ex.map(build_one, range(nlist)):
                self.leaves[l] = idx

    def build(self, base, build_threads=64):
        base = np.ascontiguousarray(base, dtype=np.float32)
        t0 = time.perf_counter(); self._train_router(base, build_threads)
        self.build_router_s = time.perf_counter() - t0
        t1 = time.perf_counter(); assign = self._assign(base, build_threads)
        self.build_assign_s = time.perf_counter() - t1
        t2 = time.perf_counter(); self._build_leaves(base, assign, build_threads)
        self.build_leaves_s = time.perf_counter() - t2
        self.build_time_s = time.perf_counter() - t0
        # leaf occupancy stats
        sizes = np.array([g.size for g in self.leaf_global_ids])
        self.leaf_stats = {"nlist": int(self.nlist), "leaf_min": int(sizes.min()),
                           "leaf_max": int(sizes.max()), "leaf_mean": float(sizes.mean()),
                           "leaf_empty": int((sizes == 0).sum())}
        return self

    # ---------- S4: query path ----------
    def set_param(self, param):
        # param = (ef, b)
        ef, b = param
        self.ef = int(ef); self.b = int(b)
        for idx in self.leaves:
            if idx is not None:
                idx.hnsw.efSearch = int(ef)

    def search(self, queries, k):
        queries = np.ascontiguousarray(queries, dtype=np.float32)
        nq = queries.shape[0]
        b = self.b
        # route -> top-b leaves
        _, leaf_assign = self.router.search(queries, b)     # (nq, b)
        qrep = np.repeat(np.arange(nq), b)                  # query id per (q,slot)
        leaves_flat = leaf_assign.reshape(-1)               # leaf id per (q,slot)
        # group (q,slot) pairs by leaf
        order = np.argsort(leaves_flat, kind="stable")
        leaves_sorted = leaves_flat[order]
        q_sorted = qrep[order]
        uniq_leaves, starts = np.unique(leaves_sorted, return_index=True)
        starts = np.append(starts, len(leaves_sorted))

        flat_q, flat_d, flat_i = [], [], []
        for li in range(len(uniq_leaves)):
            leaf = int(uniq_leaves[li])
            idx = self.leaves[leaf] if leaf >= 0 else None   # leaf<0 => empty routing slot
            qrows = q_sorted[starts[li]:starts[li + 1]]
            if idx is None or qrows.size == 0:
                # empty leaf: emit k padding entries per query so group size stays b*k
                p = qrows.size
                flat_q.append(np.repeat(qrows, k))
                flat_d.append(np.full(p * k, np.inf, dtype=np.float32))
                flat_i.append(np.full(p * k, -1, dtype=np.int64))
                continue
            D, I = idx.search(np.ascontiguousarray(queries[qrows]), k)  # (p,k) local
            gid = self.leaf_global_ids[leaf]
            G = np.where(I >= 0, gid[np.clip(I, 0, gid.size - 1)], -1).astype(np.int64)
            Df = D.astype(np.float32)
            Df[I < 0] = np.inf
            flat_q.append(np.repeat(qrows, k))
            flat_d.append(Df.reshape(-1))
            flat_i.append(G.reshape(-1))

        fq = np.concatenate(flat_q)
        fd = np.concatenate(flat_d)
        fi = np.concatenate(flat_i)
        # each query has exactly b*k candidates -> sort by (q, dist), reshape, take top-k
        o = np.lexsort((fd, fq))
        ids_sorted = fi[o]
        out = ids_sorted.reshape(nq, b * k)[:, :k]
        return np.ascontiguousarray(out)

    # ---------- memory ----------
    def index_bytes(self):
        total = faiss.serialize_index(self.router).nbytes
        for idx in self.leaves:
            if idx is not None:
                total += faiss.serialize_index(idx).nbytes
        # global-id maps
        total += sum(g.nbytes for g in self.leaf_global_ids)
        return int(total)
