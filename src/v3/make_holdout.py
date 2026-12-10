"""v3 stage 0: hold out a random share of an ordered stream as *queries with a timestamp*.

Purpose
  The calibration study needs many queries per stream state, in two regimes: stationary (drawn
  from the whole collection) and tracking (drawn from the part of the stream that is currently
  live). Holding out base vectors gives both: a held-out vector is never indexed, and its position
  in the stream says when it is "current".

argv   --dataset {sift_clu,sift_rnd,gist_clu,gist_rnd,msturing} --frac 0.03 --seed 0
in     the v2 stream ($V2_DATA/<dataset>_base.npy, or the MS-Turing .fbin)
out    $V2_DATA/<dataset>h_base.npy     kept vectors, stream order preserved
       $V2_DATA/<dataset>h_hold.npy     held-out vectors (queries)
       $V2_DATA/<dataset>h_holdpos.npy  for each held-out vector, its position in the kept stream
"""
import argparse
import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "v2"))
from run_stream import load

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True)
ap.add_argument("--frac", type=float, default=0.03)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
out = os.environ.get("V2_DATA", "data_v2")
base, _ = load(a.dataset)
n = base.shape[0]
rng = np.random.default_rng(a.seed + 7919)
held = np.zeros(n, bool)
held[rng.choice(n, int(round(a.frac * n)), replace=False)] = True
pos = (np.cumsum(~held) - (~held))[held]            # kept vectors before each held-out one
for name, arr in (("base", np.ascontiguousarray(base[~held], dtype=np.float32)),
                  ("hold", np.ascontiguousarray(base[held], dtype=np.float32)),
                  ("holdpos", pos.astype(np.int64))):
    p = f"{out}/{a.dataset}h_{name}.npy"
    np.save(p + ".tmp.npy", arr)
    os.replace(p + ".tmp.npy", p)
    print("wrote", p, arr.shape, flush=True)
print("DONE", flush=True)
