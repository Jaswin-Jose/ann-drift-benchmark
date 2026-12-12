"""Index variants ("arms") for the streaming / drift experiments.

The five main arms all implement the same DriftIndex interface (ingest, remove, maybe_maintain,
set_param, search, maintenance_stats, index_bytes), so the driver treats them identically. A1, A2, C0, C1 and C3 are the arm
labels used in the result files:

  A1  PartitionedDriftIndex(leaf="hnsw", trigger="drift")        # HNSW leaves, drift-triggered
  A2  PartitionedDriftIndex(leaf="flat", trigger="drift")        # flat (exact) leaves, drift-triggered
  C3  PartitionedDriftIndex(leaf="hnsw", trigger="cardinality")  # same leaves as A1, so A1 vs C3
                                                                  # isolates the trigger type (GTI-like)
  C0  PartitionedDriftIndex(leaf="hnsw", trigger="none")         # no maintenance: lower bound
  C1  MonolithicRebuildIndex                                     # flat HNSW + periodic global rebuild

make_arm() also builds flat-leaf arms D (drift trigger), Q (query trigger) and N (none), and the
full-recluster baseline R (see make_arm).

Shared mechanics:
  * inserts -> route to nearest centroid, add to that leaf.
  * deletes -> tombstone (boolean over base ids); search filters tombstoned, leaf regen physically
    drops them (faiss HNSW has no delete -> tombstone is the standard approach).
  * maintenance (drift/cardinality): split over-full/drifted leaves via 2-means, merge under-full
    into nearest leaf, and rebuild only the affected leaf graphs (not the whole index). Maintenance
    time is attributed to regions via the workload RegionModel, so we can check whether the
    trigger ever spent time on the query-hot region R_q.
  * search: route to top-b leaves, search each, filter tombstones, merge global top-k (lexsort).
"""
from __future__ import annotations
import time
import numpy as np
import faiss


def _faiss_threads(n):
    faiss.omp_set_num_threads(int(n))


class _Leaf:
    __slots__ = ("ids", "index", "centroid", "radius", "access")

    def __init__(self, ids, index, centroid, radius):
        self.ids = ids            # np.int64 base ids, in add order
        self.index = index        # faiss index (HNSW or Flat) or None (empty)
        self.centroid = centroid  # (d,) float32
        self.radius = radius      # mean member-centroid dist at (re)build (for drift signal)
        self.access = 0.0         # query-access count since last maintain (CrackIVF-style trigger)


class PartitionedDriftIndex:
    def __init__(self, base, init_live_ids, regions=None, leaf="hnsw", trigger="drift",
                 nlist=1000, leaf_M=16, leaf_efC=200, b=8, ef=64, seed=0,
                 split_drift=0.5, split_cap_mult=2.0, merge_floor_mult=0.25, threads=32,
                 query_split_mult=3.0, recluster_every=1):
        self.base = base
        self.d = base.shape[1]
        self.leaf_type = leaf
        self.trigger = trigger
        self.name = {"hnsw": {"drift": "A1", "cardinality": "C3", "none": "C0"},
                     "flat": {"drift": "A2"}}.get(leaf, {}).get(trigger, f"{leaf}_{trigger}")
        self.leaf_M, self.leaf_efC, self.b, self.ef = leaf_M, leaf_efC, b, ef
        self.regions = regions
        self.split_drift, self.split_cap_mult, self.merge_floor_mult = (
            split_drift, split_cap_mult, merge_floor_mult)
        self.query_split_mult = query_split_mult
        self.recluster_every = max(1, int(recluster_every))   # full-recluster trigger: rebuild every Nth maintain call
        self.threads = threads
        self.is_deleted = np.zeros(base.shape[0], bool)
        self._nlist = nlist                       # target nlist (used by the full-recluster baseline)
        self.target_leaf = max(1, len(init_live_ids) // nlist)
        self._stats = {"splits": 0, "merges": 0, "leaves_rebuilt": 0, "vectors_moved": 0,
                       "regen_s": 0.0, "per_region_regen_s": {"R_d": 0.0, "R_q": 0.0, "rest": 0.0},
                       "n_maintain_calls": 0}
        self._build_initial(init_live_ids, nlist, seed)

    # ---------- build ----------
    def _new_leaf_index(self, vecs):
        if self.leaf_type == "hnsw":
            idx = faiss.IndexHNSWFlat(self.d, self.leaf_M, faiss.METRIC_L2)
            idx.hnsw.efConstruction = self.leaf_efC
            idx.hnsw.efSearch = self.ef
        else:
            idx = faiss.IndexFlatL2(self.d)
        if len(vecs):
            idx.add(np.ascontiguousarray(vecs, dtype=np.float32))
        return idx

    def _radius(self, vecs, centroid):
        if len(vecs) == 0:
            return 0.0
        return float(np.sqrt(((vecs - centroid) ** 2).sum(1)).mean())

    def _build_initial(self, ids, nlist, seed):
        _faiss_threads(self.threads)
        ids = np.ascontiguousarray(ids).astype(np.int64)
        km = faiss.Kmeans(self.d, nlist, niter=15, seed=int(seed), verbose=False,
                          max_points_per_centroid=10_000_000)
        km.train(np.ascontiguousarray(self.base[ids]))
        cent = km.centroids.reshape(nlist, self.d).astype(np.float32)
        self._set_router(cent)
        _, asn = self.router.search(np.ascontiguousarray(self.base[ids]), 1)
        asn = asn.reshape(-1)
        self.leaves = []
        for c in range(nlist):
            mem = ids[asn == c]
            vecs = self.base[mem]
            self.leaves.append(_Leaf(mem.astype(np.int64), self._new_leaf_index(vecs),
                                     cent[c], self._radius(vecs, cent[c])))

    def _set_router(self, centroids):
        self.centroids = np.ascontiguousarray(centroids, dtype=np.float32)
        self.router = faiss.IndexFlatL2(self.d)
        self.router.add(self.centroids)

    # ---------- stream ----------
    def ingest(self, ids, base=None):
        ids = np.ascontiguousarray(ids).astype(np.int64)
        if ids.size == 0:
            return
        _faiss_threads(self.threads)
        self.is_deleted[ids] = False
        _, asn = self.router.search(np.ascontiguousarray(self.base[ids]), 1)
        asn = asn.reshape(-1)
        for c in np.unique(asn):
            sel = ids[asn == c]
            lf = self.leaves[c]
            lf.index.add(np.ascontiguousarray(self.base[sel], dtype=np.float32))
            lf.ids = np.concatenate([lf.ids, sel])

    def remove(self, ids):
        ids = np.ascontiguousarray(ids).astype(np.int64)
        self.is_deleted[ids] = True

    def _occupancy(self, lf):
        return int((~self.is_deleted[lf.ids]).sum()) if lf.ids.size else 0

    # ---------- maintenance ----------
    def _region_of_centroid(self, centroid):
        if self.regions is None:
            return "rest"
        return self.regions.LABELS[int(self.regions.region_of(centroid[None, :])[0])]

    def _rebuild_leaf(self, lf):
        """Physically drop tombstones + rebuild this leaf's index from current live members."""
        live = lf.ids[~self.is_deleted[lf.ids]]
        vecs = self.base[live]
        lf.ids = live.astype(np.int64)
        lf.index = self._new_leaf_index(vecs)
        lf.radius = self._radius(vecs, lf.centroid)

    def maybe_maintain(self, signals=None):
        if self.trigger == "none":
            self._stats["n_maintain_calls"] += 1
            return self._stats
        if self.trigger == "recluster":
            # Full-recluster baseline: re-run k-means and rebuild every leaf (same partitioned
            # architecture) every `recluster_every` maintain calls. This is the global-rebuild
            # reference for A1. Between rebuilds nothing is done, so the index goes stale and the
            # measured per-query cost includes that staleness.
            self._stats["n_maintain_calls"] += 1
            if self._stats["n_maintain_calls"] % self.recluster_every != 0:
                return self._stats                            # stale between rebuilds (measured)
            live = np.concatenate([lf.ids[~self.is_deleted[lf.ids]] for lf in self.leaves
                                   if lf.ids.size]) if self.leaves else np.array([], np.int64)
            if live.size >= self._nlist:
                t0 = time.perf_counter()
                self._build_initial(live, self._nlist, seed=0)
                dt = time.perf_counter() - t0
                self._stats["regen_s"] += dt; self._stats["leaves_rebuilt"] += self._nlist
                self._stats["vectors_moved"] += int(live.size)
            return self._stats
        _faiss_threads(self.threads)
        self._stats["n_maintain_calls"] += 1
        cap = self.split_cap_mult * self.target_leaf
        floor = self.merge_floor_mult * self.target_leaf
        # query-trigger (CrackIVF-style): split leaves whose query-access is a multiple of the mean
        qthresh = np.inf
        if self.trigger == "query":
            accs = np.array([lf.access for lf in self.leaves if lf.index is not None], float)
            nz = accs[accs > 0]
            qthresh = nz.mean() * self.query_split_mult if nz.size else np.inf
        new_leaves = []
        for lf in self.leaves:
            occ = self._occupancy(lf)
            if occ == 0:
                continue
            live = lf.ids[~self.is_deleted[lf.ids]]
            vecs = self.base[live]
            # drift signal: centroid displacement normalized by leaf radius
            disp = float(np.sqrt(((vecs.mean(0) - lf.centroid) ** 2).sum())) if occ else 0.0
            drifted = (self.trigger == "drift" and lf.radius > 0 and disp / lf.radius > self.split_drift)
            query_hot = (self.trigger == "query" and lf.access > qthresh)
            overfull = occ > cap
            do_split = overfull or drifted or query_hot
            if do_split and occ >= 4:
                t0 = time.perf_counter()
                km = faiss.Kmeans(self.d, 2, niter=10, seed=0, verbose=False,
                                  max_points_per_centroid=10_000_000)
                km.train(np.ascontiguousarray(vecs))
                cc = km.centroids.reshape(2, self.d).astype(np.float32)
                q = faiss.IndexFlatL2(self.d); q.add(cc)
                _, a = q.search(np.ascontiguousarray(vecs), 1); a = a.reshape(-1)
                for j in (0, 1):
                    mem = live[a == j]
                    if mem.size == 0:
                        continue
                    v = self.base[mem]
                    new_leaves.append(_Leaf(mem.astype(np.int64), self._new_leaf_index(v),
                                            cc[j], self._radius(v, cc[j])))
                lf.ids = np.array([], np.int64); lf.index = None     # mark old leaf dead
                dt = time.perf_counter() - t0
                self._stats["splits"] += 1; self._stats["leaves_rebuilt"] += 2
                self._stats["vectors_moved"] += int(live.size); self._stats["regen_s"] += dt
                self._stats["per_region_regen_s"][self._region_of_centroid(lf.centroid)] += dt
            # Leaves that did not trigger are left alone on purpose: only affected leaves are
            # rebuilt, which is where the cost saving comes from. Their tombstones are filtered
            # at search time and dropped only when the leaf later splits or merges.

        # merges: under-full surviving leaves fold into nearest surviving centroid
        survivors = [lf for lf in self.leaves if lf.index is not None] + new_leaves
        kept = []
        for lf in survivors:
            occ = self._occupancy(lf)
            if occ == 0:
                continue
            if occ < floor and len(kept) > 0:
                t0 = time.perf_counter()
                cents = np.stack([k.centroid for k in kept])
                tgt = int(np.argmin(((cents - lf.centroid) ** 2).sum(1)))
                k = kept[tgt]
                live = lf.ids[~self.is_deleted[lf.ids]]
                k.ids = np.concatenate([k.ids, live])
                self._rebuild_leaf(k)
                dt = time.perf_counter() - t0
                self._stats["merges"] += 1; self._stats["leaves_rebuilt"] += 1
                self._stats["vectors_moved"] += int(live.size); self._stats["regen_s"] += dt
                self._stats["per_region_regen_s"][self._region_of_centroid(lf.centroid)] += dt
            else:
                kept.append(lf)
        self.leaves = kept
        self._set_router(np.stack([lf.centroid for lf in self.leaves]))
        for lf in self.leaves:          # reset query-access window after each maintain
            lf.access = 0.0
        return self._stats

    # ---------- search ----------
    def set_param(self, ef_b):
        self.ef, self.b = int(ef_b[0]), int(ef_b[1])
        if self.leaf_type == "hnsw":
            for lf in self.leaves:
                if lf.index is not None:
                    lf.index.hnsw.efSearch = self.ef

    def search(self, queries, k):
        _faiss_threads(self.threads)
        queries = np.ascontiguousarray(queries, dtype=np.float32)
        nq, b = queries.shape[0], self.b
        kf = k * 3                                   # over-fetch to survive tombstone filtering
        nl = len(self.leaves)
        b = min(b, nl)
        _, leaf_assign = self.router.search(queries, b)
        qrep = np.repeat(np.arange(nq), b)
        leaves_flat = leaf_assign.reshape(-1)
        order = np.argsort(leaves_flat, kind="stable")
        ls, qs = leaves_flat[order], qrep[order]
        uniq, starts = np.unique(ls, return_index=True); starts = np.append(starts, len(ls))
        fq, fd, fi = [], [], []
        for li in range(len(uniq)):
            leaf = int(uniq[li])
            qrows = qs[starts[li]:starts[li + 1]]
            lf = self.leaves[leaf] if 0 <= leaf < nl else None
            if lf is None or lf.index is None or lf.ids.size == 0 or qrows.size == 0:
                p = qrows.size
                fq.append(np.repeat(qrows, kf)); fd.append(np.full(p * kf, np.inf, np.float32))
                fi.append(np.full(p * kf, -1, np.int64)); continue
            lf.access += float(qrows.size)          # query-access count (signal for the CrackIVF-style query trigger)
            kk = min(kf, lf.ids.size)
            D, I = lf.index.search(np.ascontiguousarray(queries[qrows]), kk)
            G = np.where(I >= 0, lf.ids[np.clip(I, 0, lf.ids.size - 1)], -1).astype(np.int64)
            Df = D.astype(np.float32); Df[I < 0] = np.inf
            Df[self.is_deleted[np.clip(G, 0, self.base.shape[0] - 1)] & (G >= 0)] = np.inf  # tombstones
            if kk < kf:                              # pad to uniform width kf
                pad = kf - kk
                G = np.concatenate([G, -np.ones((G.shape[0], pad), np.int64)], 1)
                Df = np.concatenate([Df, np.full((Df.shape[0], pad), np.inf, np.float32)], 1)
            fq.append(np.repeat(qrows, kf)); fd.append(Df.reshape(-1)); fi.append(G.reshape(-1))
        fq = np.concatenate(fq); fd = np.concatenate(fd); fi = np.concatenate(fi)
        o = np.lexsort((fd, fq))
        return np.ascontiguousarray(fi[o].reshape(nq, b * kf)[:, :k])

    def maintenance_stats(self):
        return dict(self._stats)

    def index_bytes(self):
        tot = int(self.centroids.nbytes)
        for lf in self.leaves:
            if lf.index is not None:
                tot += int(faiss.serialize_index(lf.index).nbytes) + int(lf.ids.nbytes)
        return tot


class MonolithicRebuildIndex:
    """Arm C1: one flat HNSW over all live vectors, with a global rebuild every `rebuild_every`
    updates (drops tombstones). Inserts add to the graph; deletes tombstone + filter at search."""
    name = "C1"

    def __init__(self, base, init_live_ids, M=16, efC=200, ef=64, rebuild_every=None, threads=32,
                 seed=0):
        self.base = base; self.d = base.shape[1]; self.M = M; self.efC = efC; self.ef = ef
        self.threads = threads
        self.rebuild_every = rebuild_every     # None => accumulate-no-rebuild (staleness curve)
        self.is_deleted = np.zeros(base.shape[0], bool)
        self._since = 0
        self._stats = {"rebuilds": 0, "regen_s": 0.0, "per_region_regen_s": {}, "vectors_moved": 0,
                       "splits": 0, "merges": 0, "leaves_rebuilt": 0}
        ids = np.ascontiguousarray(init_live_ids).astype(np.int64)
        np.random.default_rng(seed).shuffle(ids)   # vary HNSW insertion order by seed
        self.ids = ids
        self._rebuild()

    def _rebuild(self):
        _faiss_threads(self.threads)
        t0 = time.perf_counter()
        live = self.ids[~self.is_deleted[self.ids]]
        idx = faiss.IndexHNSWFlat(self.d, self.M, faiss.METRIC_L2)
        idx.hnsw.efConstruction = self.efC; idx.hnsw.efSearch = self.ef
        idx.add(np.ascontiguousarray(self.base[live], dtype=np.float32))
        self.index = idx; self.ids = live.astype(np.int64)
        dt = time.perf_counter() - t0
        self._stats["rebuilds"] += 1; self._stats["regen_s"] += dt
        self._stats["vectors_moved"] += int(live.size)

    def ingest(self, ids, base=None):
        ids = np.ascontiguousarray(ids).astype(np.int64)
        if ids.size == 0:
            return
        _faiss_threads(self.threads)
        self.is_deleted[ids] = False
        self.index.add(np.ascontiguousarray(self.base[ids], dtype=np.float32))
        self.ids = np.concatenate([self.ids, ids]); self._since += ids.size

    def remove(self, ids):
        ids = np.ascontiguousarray(ids).astype(np.int64)
        self.is_deleted[ids] = True; self._since += ids.size

    def maybe_maintain(self, signals=None):
        if self.rebuild_every is not None and self._since >= self.rebuild_every:
            self._rebuild(); self._since = 0
        return self._stats

    def set_param(self, ef_b):
        self.ef = int(ef_b[0]); self.index.hnsw.efSearch = self.ef

    def search(self, queries, k):
        _faiss_threads(self.threads)
        kf = k * 3
        D, I = self.index.search(np.ascontiguousarray(queries, dtype=np.float32), min(kf, self.ids.size))
        G = np.where(I >= 0, self.ids[np.clip(I, 0, self.ids.size - 1)], -1).astype(np.int64)
        Df = D.astype(np.float32); Df[I < 0] = np.inf
        Df[self.is_deleted[np.clip(G, 0, self.base.shape[0] - 1)] & (G >= 0)] = np.inf
        out = np.full((queries.shape[0], k), -1, np.int64)
        for i in range(queries.shape[0]):
            o = np.argsort(Df[i])[:k]; out[i] = G[i][o]
        return out

    def maintenance_stats(self):
        return dict(self._stats)

    def index_bytes(self):
        return int(faiss.serialize_index(self.index).nbytes + self.ids.nbytes)


def make_arm(name, base, init_live_ids, regions=None, nlist=1000, b=8, ef=64,
             rebuild_every=None, threads=32, index_seed=0, c1_M=16, leaf_M=16, recluster_every=1):
    cfg = {"A1": ("hnsw", "drift"), "A2": ("flat", "drift"),
           "C3": ("hnsw", "cardinality"), "C0": ("hnsw", "none"),
           # Flat-leaf arms for comparing trigger types: D = data-drift trigger (same as A2),
           # Q = query trigger (CrackIVF-style), N = no maintenance.
           "D": ("flat", "drift"), "Q": ("flat", "query"), "N": ("flat", "none"),
           # R = full-recluster baseline: re-run k-means and rebuild all HNSW leaves every
           # `recluster_every` maintain calls (one call per checkpoint). Same architecture as A1, rebuilt from scratch, so it is
           # the global-rebuild reference for A1.
           "R": ("hnsw", "recluster")}
    if name == "C1":   # accumulate-no-rebuild when rebuild_every=None (the staleness-curve mode)
        return MonolithicRebuildIndex(base, init_live_ids, M=c1_M, ef=ef,
                                      rebuild_every=rebuild_every, threads=threads, seed=index_seed)
    leaf, trig = cfg[name]
    return PartitionedDriftIndex(base, init_live_ids, regions=regions, leaf=leaf, trigger=trig,
                                 nlist=nlist, leaf_M=leaf_M, b=b, ef=ef, threads=threads,
                                 seed=index_seed, recluster_every=recluster_every)
