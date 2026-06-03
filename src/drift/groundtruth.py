"""State-keyed exact ground truth for the drift harness (Step 0; refinement 2).

GT at a checkpoint = exact top-k (IndexFlatL2) of ALL test queries vs the LIVE base subset at
that checkpoint, returned as **base-index** neighbor ids. It depends only on the live-set
trajectory => keyed by (dataset, workload.state_key, checkpoint). It is therefore SHARED across:
every arm, every seed, and every rho/query-schedule (those change query weighting, not the live
set). Cached to disk; computed once per state. This is the dominant compute lever.
"""
from __future__ import annotations
import os
import numpy as np
import faiss

CACHE = "results/gt_cache"


def gt_path(dataset: str, state_key: str, ckpt: int, k: int) -> str:
    return os.path.join(CACHE, f"{dataset}_{state_key}_k{k}_ck{ckpt:03d}.npy")


def compute_gt_at(base: np.ndarray, test: np.ndarray, live_ids: np.ndarray, k: int,
                  threads: int = 64) -> np.ndarray:
    """Exact top-k base-indices for each test query vs base[live_ids]."""
    faiss.omp_set_num_threads(threads)
    sub = np.ascontiguousarray(base[live_ids])
    index = faiss.IndexFlatL2(base.shape[1])
    index.add(sub)
    _, loc = index.search(np.ascontiguousarray(test), k)        # local indices into `sub`
    loc = np.clip(loc, 0, live_ids.size - 1)
    return live_ids[loc].astype(np.int64)                       # map back to base indices


def get_gt(workload, dataset: str, k: int = 10, threads: int = 64, recompute=False) -> dict:
    """Return {ckpt_i: gt_array (n_test,k) of base indices}, computing+caching per checkpoint."""
    os.makedirs(CACHE, exist_ok=True)
    sk = workload.state_key()
    out = {}
    for i, _frac in workload.checkpoints():
        p = gt_path(dataset, sk, i, k)
        if os.path.exists(p) and not recompute:
            out[i] = np.load(p)
        else:
            gt = compute_gt_at(workload.base, workload.test, workload.live_ids_at(i), k, threads)
            np.save(p, gt)
            out[i] = gt
    return out
