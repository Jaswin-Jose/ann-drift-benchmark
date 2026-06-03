"""Dataset loaders + exact-kNN ground truth (S0).

All datasets are ann-benchmarks HDF5 files with keys:
  train      (n_base, d)  float32   base vectors
  test       (n_query, d) float32   query vectors
  neighbors  (n_query, 100) int32   exact top-100 NN indices (ground truth)
  distances  (n_query, 100) float32 exact L2 distances
attrs['distance'] == 'euclidean'  (L2)

For the SIFT100K proxy we slice the first 100k base vectors and recompute exact GT
with a brute-force FAISS IndexFlatL2 (cached to disk), since the NN of a 100k subset
differ from those of the full 1M base.
"""
from __future__ import annotations
import os
from dataclasses import dataclass
import numpy as np
import h5py


@dataclass
class Dataset:
    name: str
    base: np.ndarray        # (n_base, d) float32, C-contiguous
    queries: np.ndarray     # (n_query, d) float32, C-contiguous
    gt: np.ndarray          # (n_query, K) int32 exact NN indices (K>=100 or recomputed)
    metric: str = "l2"

    @property
    def d(self) -> int:
        return self.base.shape[1]

    @property
    def n_base(self) -> int:
        return self.base.shape[0]

    @property
    def n_query(self) -> int:
        return self.queries.shape[0]


def _as_f32c(a: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float32)


def load_hdf5(path: str, name: str) -> Dataset:
    with h5py.File(path, "r") as f:
        base = _as_f32c(f["train"][:])
        queries = _as_f32c(f["test"][:])
        gt = np.ascontiguousarray(f["neighbors"][:], dtype=np.int64)
        metric = f.attrs.get("distance", "euclidean")
    metric = "l2" if str(metric).lower() in ("euclidean", "l2") else str(metric)
    return Dataset(name=name, base=base, queries=queries, gt=gt, metric=metric)


def exact_gt(base: np.ndarray, queries: np.ndarray, k: int, threads: int = 64) -> np.ndarray:
    """Exact top-k L2 ground truth via brute-force FAISS IndexFlatL2."""
    import faiss
    faiss.omp_set_num_threads(threads)
    index = faiss.IndexFlatL2(base.shape[1])
    index.add(_as_f32c(base))
    _, idx = index.search(_as_f32c(queries), k)
    return np.ascontiguousarray(idx, dtype=np.int64)


def load_sift100k(sift1m: Dataset, n_base: int, gt_cache: str, k: int = 100,
                  threads: int = 64) -> Dataset:
    """First n_base vectors of SIFT1M base, same query set, exact GT recomputed+cached."""
    base = _as_f32c(sift1m.base[:n_base])
    queries = sift1m.queries
    if os.path.exists(gt_cache):
        gt = np.load(gt_cache)
    else:
        gt = exact_gt(base, queries, k, threads=threads)
        os.makedirs(os.path.dirname(gt_cache), exist_ok=True)
        np.save(gt_cache, gt)
    return Dataset(name="sift100k", base=base, queries=queries, gt=gt, metric="l2")


def subsample_queries(ds: Dataset, n: int | None, seed: int) -> Dataset:
    """Deterministically subsample the query set (for per-seed variation)."""
    if n is None or n >= ds.n_query:
        return ds
    rng = np.random.default_rng(seed)
    sel = rng.choice(ds.n_query, size=n, replace=False)
    sel.sort()
    return Dataset(name=ds.name, base=ds.base,
                   queries=_as_f32c(ds.queries[sel]),
                   gt=np.ascontiguousarray(ds.gt[sel]), metric=ds.metric)
