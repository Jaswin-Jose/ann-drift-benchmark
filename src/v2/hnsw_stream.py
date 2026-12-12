"""v2 graph baseline: a monolithic HNSW under the same sliding-window stream, evaluated with a
matched-recall sweep over efSearch (efSearch is chosen per state to reach the recall target).

Two variants
  tomb     one graph, inserts appended, deletes handled by an id filter (tombstones), no rebuild
  fresh    a graph rebuilt from scratch on the live set at the evaluated state
Cost is reported as distance computations per query (faiss hnsw_stats.ndis) at the smallest
efSearch reaching each recall target, plus single-thread ms/query (load-sensitive, indicative).

argv   --M 32 --efc 200 --L 5000000 --step 250000 --eval-every 4 --fresh-states 0,10,20
out    results/v2/msturing_hnsw_M<M>.json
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

TARGETS = (0.90, 0.95, 0.99)
EFS = [10, 14, 20, 28, 40, 56, 80, 112, 160, 224, 320, 448, 640, 896, 1280, 1792, 2560, 3584]


def recall(I, gt, k=10):
    return float(np.mean([len(set(I[q, :k]) & set(gt[q, :k])) for q in range(gt.shape[0])])) / k


def sweep(index, queries, gt, lo, hi, offset=0):
    """Smallest ef per recall target; ids are filtered to the live range [lo,hi)."""
    sel = faiss.IDSelectorRange(int(lo - offset), int(hi - offset))
    rows, res = [], {}
    for ef in EFS:
        params = faiss.SearchParametersHNSW(sel=sel, efSearch=int(ef))
        faiss.cvar.hnsw_stats.reset()
        faiss.omp_set_num_threads(core.THREADS)
        _, I = index.search(queries, 10, params=params)
        ndis = faiss.cvar.hnsw_stats.n3 / queries.shape[0]   # faiss 1.8.0: n3 accumulates level-0 distance computations; .ndis stays 0
        r = recall(I + offset, gt)
        rows.append((ef, r, ndis))
        if r >= TARGETS[-1]:
            break
    for t in TARGETS:
        hit = [x for x in rows if x[1] >= t]
        if hit:
            ef, r, ndis = hit[0]
            faiss.omp_set_num_threads(1)
            params = faiss.SearchParametersHNSW(sel=sel, efSearch=int(ef))
            t0 = time.perf_counter()
            index.search(queries[:1000], 10, params=params)
            ms = (time.perf_counter() - t0)
            faiss.omp_set_num_threads(core.THREADS)
            res[f"ef@{t}"], res[f"dc@{t}"], res[f"ms1t@{t}"] = int(ef), float(ndis), float(ms)
        else:
            res[f"ef@{t}"] = res[f"dc@{t}"] = res[f"ms1t@{t}"] = None
    res["curve"] = [[int(a), float(b), float(c)] for a, b, c in rows]
    return res


def new_index(d, M, efc):
    idx = faiss.IndexHNSWFlat(d, M, faiss.METRIC_L2)
    idx.hnsw.efConstruction = efc
    return idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--M", type=int, default=32)
    ap.add_argument("--efc", type=int, default=200)
    ap.add_argument("--L", type=int, default=5_000_000)
    ap.add_argument("--step", type=int, default=250_000)
    ap.add_argument("--eval-every", type=int, default=4)
    ap.add_argument("--fresh-states", default="10,20")
    ap.add_argument("--nq", type=int, default=2000)
    args = ap.parse_args()
    root = os.environ.get("R4_DATA", "data/t3")
    base = core.read_fbin(f"{root}/msturing-10M-clustered.fbin")
    queries = np.ascontiguousarray(core.read_fbin(f"{root}/queries_10K.fbin")[:args.nq])
    st = core.Stream(base, queries, args.L, args.step, "msturing")
    d = base.shape[1]
    path = f"results/v2/msturing_hnsw_M{args.M}.json"
    out = {"_config": vars(args), "tomb": [], "fresh": []}

    def save():
        with open(path + ".tmp", "w") as f:
            json.dump(out, f, indent=1, default=float)
        os.replace(path + ".tmp", path)

    idx = new_index(d, args.M, args.efc)
    t0 = time.perf_counter()
    idx.add(base[:args.L])
    build_s = time.perf_counter() - t0
    print(f"[hnsw] initial build {build_s:.0f}s", flush=True)
    add_s = 0.0
    for i in range(st.n_states):
        lo, hi = st.live_range(i)
        if i > 0:
            t0 = time.perf_counter()
            idx.add(base[hi - args.step:hi])
            add_s += time.perf_counter() - t0
        if i % args.eval_every == 0:
            r = sweep(idx, queries, st.gt(i), lo, hi)
            r.update(state=i, build_s=build_s, cum_add_s=add_s, n_in_graph=int(idx.ntotal))
            out["tomb"].append(r)
            save()
            print(f"  [tomb] s{i:02d} dc90={r['dc@0.9']} dc95={r['dc@0.95']} dc99={r['dc@0.99']} "
                  f"ef90={r['ef@0.9']} add_s={add_s:.0f}", flush=True)
    del idx
    for i in [int(x) for x in args.fresh_states.split(",") if x]:
        lo, hi = st.live_range(i)
        f = new_index(d, args.M, args.efc)
        t0 = time.perf_counter()
        f.add(base[lo:hi])
        bs = time.perf_counter() - t0
        r = sweep(f, queries, st.gt(i), lo, hi, offset=lo)
        r.update(state=i, build_s=bs)
        out["fresh"].append(r)
        save()
        print(f"  [fresh] s{i:02d} dc90={r['dc@0.9']} dc95={r['dc@0.95']} dc99={r['dc@0.99']} "
              f"build_s={bs:.0f}", flush=True)
        del f
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
