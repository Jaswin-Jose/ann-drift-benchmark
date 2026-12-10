"""Build ordered sliding-window streams from static ANN-benchmarks datasets.

  <name>_clu  rotating drift: k-means the base set into 64 clusters, emit cluster by cluster in a
              seeded random cluster order (the construction behind BigANN's clustered runbooks)
  <name>_rnd  control: seeded random order (turnover with no distribution shift)

argv   --dataset {sift,gist} --seed 0
in     data/<sift-128|gist-960>-euclidean.hdf5
out    $V2_DATA/<name>_{clu,rnd}_base.npy and _queries.npy
"""
import argparse
import os
import sys
import numpy as np
import h5py

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
src = {"sift": "data/sift-128-euclidean.hdf5", "gist": "data/gist-960-euclidean.hdf5"}[a.dataset]
out = os.environ.get("V2_DATA", "data_v2")
os.makedirs(out, exist_ok=True)
with h5py.File(src, "r") as f:
    base = np.ascontiguousarray(f["train"][:], dtype=np.float32)
    q = np.ascontiguousarray(f["test"][:], dtype=np.float32)
rng = np.random.default_rng(a.seed)
cent, _ = core.kmeans(base, 64, niter=20, seed=a.seed)
lab = core.nearest(cent, base)
corder = rng.permutation(64)
pos = np.empty(64, np.int64)
pos[corder] = np.arange(64)
key = pos[lab] + rng.random(base.shape[0])          # cluster rank, shuffled within cluster
clu = np.argsort(key, kind="stable")
rnd = rng.permutation(base.shape[0])
for tag, o in (("clu", clu), ("rnd", rnd)):
    np.save(f"{out}/{a.dataset}_{tag}_base.npy", base[o])
    np.save(f"{out}/{a.dataset}_{tag}_queries.npy", q)
    print("wrote", a.dataset, tag, base.shape, q.shape, flush=True)
print("DONE")
