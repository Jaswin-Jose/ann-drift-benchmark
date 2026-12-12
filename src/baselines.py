"""Baseline index wrappers: flat HNSW + IVF-PQ + IVFFlat, all FAISS, L2 metric.

Each wrapper exposes a uniform interface:
  build(base) -> self ; set_param(p) ; search(queries, k) -> ids
plus build_time_s and an index-bytes accessor, so the evaluation code treats them identically.
"""
from __future__ import annotations
import time
import numpy as np
import faiss


def set_faiss_threads(n: int):
    faiss.omp_set_num_threads(int(n))


class FlatL2:
    """Exact brute-force L2. Used to check the evaluation code: its recall@10 must be 1."""
    name = "flat_l2"

    def __init__(self):
        self.index = None
        self.build_time_s = 0.0

    def build(self, base, build_threads=64):
        set_faiss_threads(build_threads)
        self.index = faiss.IndexFlatL2(base.shape[1])
        t0 = time.perf_counter()
        self.index.add(base)
        self.build_time_s = time.perf_counter() - t0
        return self

    def set_param(self, p):  # no params
        pass

    def search(self, queries, k):
        _, ids = self.index.search(queries, k)
        return ids


class HNSW:
    """Flat HNSW (FAISS IndexHNSWFlat). Sweep `ef` (efSearch) to trace the frontier."""
    name = "hnsw"

    def __init__(self, M=16, efConstruction=500):
        self.M = M
        self.efConstruction = efConstruction
        self.index = None
        self.build_time_s = 0.0

    def build(self, base, build_threads=64):
        set_faiss_threads(build_threads)
        index = faiss.IndexHNSWFlat(base.shape[1], self.M, faiss.METRIC_L2)
        index.hnsw.efConstruction = self.efConstruction
        t0 = time.perf_counter()
        index.add(base)
        self.build_time_s = time.perf_counter() - t0
        self.index = index
        return self

    def set_param(self, ef):
        self.index.hnsw.efSearch = int(ef)

    def search(self, queries, k):
        _, ids = self.index.search(queries, k)
        return ids


class IVFPQ:
    """IVF-PQ (FAISS IndexIVFPQ). Sweep `nprobe`."""
    name = "ivfpq"

    def __init__(self, nlist=1024, m=16, nbits=8):
        self.nlist = nlist
        self.m = m
        self.nbits = nbits
        self.index = None
        self.build_time_s = 0.0

    def build(self, base, build_threads=64, train_sample=None):
        set_faiss_threads(build_threads)
        d = base.shape[1]
        quantizer = faiss.IndexFlatL2(d)
        index = faiss.IndexIVFPQ(quantizer, d, self.nlist, self.m, self.nbits,
                                 faiss.METRIC_L2)
        rng = np.random.default_rng(0)
        if train_sample and train_sample < base.shape[0]:
            sel = rng.choice(base.shape[0], size=train_sample, replace=False)
            train = np.ascontiguousarray(base[sel])
        else:
            train = base
        t0 = time.perf_counter()
        index.train(train)
        index.add(base)
        self.build_time_s = time.perf_counter() - t0
        self.index = index
        return self

    def set_param(self, nprobe):
        self.index.nprobe = int(nprobe)

    def search(self, queries, k):
        _, ids = self.index.search(queries, k)
        return ids


class IVFFlat:
    """IVFFlat (no PQ). Isolates IVF routing quality; recall@10 -> ~1.0 as nprobe->nlist."""
    name = "ivfflat"

    def __init__(self, nlist=1024):
        self.nlist = nlist
        self.index = None
        self.build_time_s = 0.0

    def build(self, base, build_threads=64, train_sample=None):
        set_faiss_threads(build_threads)
        d = base.shape[1]
        quantizer = faiss.IndexFlatL2(d)
        index = faiss.IndexIVFFlat(quantizer, d, self.nlist, faiss.METRIC_L2)
        rng = np.random.default_rng(0)
        if train_sample and train_sample < base.shape[0]:
            sel = rng.choice(base.shape[0], size=train_sample, replace=False)
            train = np.ascontiguousarray(base[sel])
        else:
            train = base
        t0 = time.perf_counter()
        index.train(train)
        index.add(base)
        self.build_time_s = time.perf_counter() - t0
        self.index = index
        return self

    def set_param(self, nprobe):
        self.index.nprobe = int(nprobe)

    def search(self, queries, k):
        _, ids = self.index.search(queries, k)
        return ids
