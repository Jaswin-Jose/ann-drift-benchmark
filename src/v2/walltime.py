"""v2 wall-clock check: do the distance-computation savings show up as real query time?

Loads partitions dumped by run_stream.py (--dump-states), materialises each as a faiss
IndexIVFFlat with exactly those centroids and assignments, sets nprobe to the smallest value
reaching the recall target (verified against exact ground truth), and times single-thread search
with the methods interleaved rep by rep so that all of them see the same machine load.

argv   --dataset msturing --nlist 4096 --state 20 --methods static,recluster,locallloyd --reps 15
out    results/v2/walltime_<dataset>_nl<nlist>_s<state>.json
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time
import numpy as np
import faiss

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core
from run_stream import load


def recall(I, gt, k=10):
    return float(np.mean([len(set(I[q, :k]) & set(gt[q, :k])) for q in range(gt.shape[0])])) / k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="msturing")
    ap.add_argument("--nlist", type=int, default=4096)
    ap.add_argument("--state", type=int, default=20)
    ap.add_argument("--L", type=int, default=5_000_000)
    ap.add_argument("--step", type=int, default=250_000)
    ap.add_argument("--methods", default="static,recluster,locallloyd")
    ap.add_argument("--reps", type=int, default=15)
    ap.add_argument("--nq", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--targets", default="0.9,0.95")
    a = ap.parse_args()
    base, queries = load(a.dataset)
    if a.nq:
        queries = np.ascontiguousarray(queries[:a.nq])
    st = core.Stream(base, queries, a.L, a.step, a.dataset)
    gt = st.gt(a.state)
    d = base.shape[1]
    idxs, out = {}, {}
    for m in a.methods.split(","):
        z = np.load(f"results/v2_state/{a.dataset}_nl{a.nlist}_{m}_seed{a.seed}_s{a.state}.npz")
        lo, hi = int(z["lo"]), int(z["hi"])
        quant = faiss.IndexFlatL2(d)
        quant.add(np.ascontiguousarray(z["cent"]))
        ivf = faiss.IndexIVFFlat(quant, d, int(z["cent"].shape[0]))
        ivf.is_trained = True
        x = np.ascontiguousarray(base[lo:hi], dtype=np.float32)
        ids = np.arange(lo, hi, dtype=np.int64)
        asg = np.ascontiguousarray(z["assign"].astype(np.int64))
        ivf.add_core(x.shape[0], faiss.swig_ptr(x), faiss.swig_ptr(ids), faiss.swig_ptr(asg))
        idxs[m] = ivf
        out[m] = {}
    faiss.omp_set_num_threads(core.THREADS)
    for t in [float(v) for v in a.targets.split(",")]:
        for m, ivf in idxs.items():
            lo_b, hi_b = 1, ivf.nlist
            while lo_b < hi_b:                                   # smallest nprobe reaching target
                mid = (lo_b + hi_b) // 2
                ivf.nprobe = mid
                _, I = ivf.search(queries, 10)
                if recall(I, gt) >= t:
                    hi_b = mid
                else:
                    lo_b = mid + 1
            ivf.nprobe = lo_b
            faiss.cvar.indexIVF_stats.reset()
            _, I = ivf.search(queries, 10)
            out[m][str(t)] = {"nprobe": lo_b, "recall": recall(I, gt),
                              "ndis": faiss.cvar.indexIVF_stats.ndis / queries.shape[0], "ms": []}
        faiss.omp_set_num_threads(1)
        qs = np.ascontiguousarray(queries[:500])
        for _ in range(a.reps):                                   # interleaved timing
            for m, ivf in idxs.items():
                ivf.nprobe = out[m][str(t)]["nprobe"]
                t0 = time.perf_counter()
                ivf.search(qs, 10)
                out[m][str(t)]["ms"].append((time.perf_counter() - t0) / qs.shape[0] * 1e3)
        faiss.omp_set_num_threads(core.THREADS)
        for m in idxs:
            r = out[m][str(t)]
            ms = np.array(r["ms"])
            r["ms_med"], r["ms_min"] = float(np.median(ms)), float(ms.min())
            print(f"  target {t} {m:>12}: nprobe={r['nprobe']} recall={r['recall']:.4f} "
                  f"ndis={r['ndis']:.0f} ms_med={r['ms_med']:.3f} ms_min={r['ms_min']:.3f}", flush=True)
    path = f"results/v2/walltime_{a.dataset}_nl{a.nlist}_s{a.state}.json"
    with open(path + ".tmp", "w") as f:
        json.dump(out, f, indent=1, default=float)
    os.replace(path + ".tmp", path)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
