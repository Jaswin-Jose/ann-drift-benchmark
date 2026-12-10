"""v3 graph-index study: does a calibrated efSearch go stale on an HNSW index under drift, and does
the online level-tracking update of calib.py hold the recall target?

Index  faiss.IndexHNSWFlat (M links per node above level 0, 2M at level 0), two update policies:
  lazy     vectors are appended as they arrive; deleted vectors stay in the graph as tombstones:
           they are still traversed but never returned (an ID selector on the live range)
  rebuild  the graph is rebuilt from scratch on the live window at every step
Rule   a fixed efSearch for every query (the standard knob). A threshold is an index into the
       candidate list [brute force, ef_max, ..., ef_min]; candidate 0 is an exact scan, so its loss is 0.
Loss   miss fraction of the exact 10 nearest live neighbours; cost = distance computations reported by
       faiss (hnsw_stats.n3 in faiss 1.8) averaged over the batch of queries searched at that efSearch.
       HNSW recall is not exactly monotone in efSearch per query, so calibration curves are made
       monotone by a running maximum (conservative); the share of non-monotone queries is reported.

argv   --dataset sift_cluh [--L 500000 --step 25000 --M 16 --efc 100 --policies lazy,rebuild --seed 0
       --max-states N --alphas 0.1,0.05 --stage2-only]
in     $V2_DATA/<dataset>_{base,hold,holdpos}.npy
out    results/v3_hnsw/<dataset>_M<M>_seed<s>/<policy>_s<NN>.npz   (per-state miss tables, resumable)
       results/v3/hnsw_<dataset>_M<M>_seed<s>.json                  (same layout as calib.py, rule "fixed")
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
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "v2"))
import core
from profiles import query_sets
from calib import run_online, summ, A_LIST, KAPPAS, K_NN, N_SEEDS

AUDIT_EF = (128, 256, 1024)
SETS = ("stat_serve", "track_serve", "stat_cal", "track_cal")


def ef_grid():
    g = list(range(10, 41)) + list(range(42, 65, 2))
    x = 64.0
    while x < 1024:
        x *= 1.1
        g.append(int(round(x)))
    return np.unique(np.clip(np.array(g + list(AUDIT_EF), np.int64), 10, 1024))


def build(x, M, efc):
    idx = faiss.IndexHNSWFlat(x.shape[1], M)
    idx.hnsw.efConstruction = efc
    idx.add(np.ascontiguousarray(x))
    return idx


def search_tables(idx, Q, gt, grid, sel, off):
    """miss (n,|grid|) uint8, pmiss[j] (n,|grid|) uint8 against the audit searches, mean ndis per ef."""
    n = Q.shape[0]
    res = {}
    ndis = np.zeros(grid.size)
    for j, ef in enumerate(grid):
        par = faiss.SearchParametersHNSW(efSearch=int(ef), sel=sel) if sel is not None \
            else faiss.SearchParametersHNSW(efSearch=int(ef))
        faiss.cvar.hnsw_stats.reset()
        _, I = idx.search(Q, K_NN, params=par)
        ndis[j] = faiss.cvar.hnsw_stats.n3 / n      # faiss 1.8 counts distance computations in n3
        res[int(ef)] = I + off                      # global stream ids; -1 + off never matches
    miss = np.empty((n, grid.size), np.uint8)
    pmiss = [np.empty((n, grid.size), np.uint8) for _ in AUDIT_EF]
    for j, ef in enumerate(grid):
        I = res[int(ef)]
        hit = (gt[:, :, None] == I[:, None, :]).any(2)
        miss[:, j] = K_NN - hit.sum(1)
        for a, efa in enumerate(AUDIT_EF):
            A = res[efa]
            ok = (A >= off) & (A[:, :, None] == I[:, None, :]).any(2)
            pmiss[a][:, j] = (A >= off).sum(1) - ok.sum(1)
    return miss, pmiss, ndis


def stage1(a, out):
    root = os.environ.get("V2_DATA", "data_v2")
    base = np.load(f"{root}/{a.dataset}_base.npy")
    hold = np.load(f"{root}/{a.dataset}_hold.npy")
    holdpos = np.load(f"{root}/{a.dataset}_holdpos.npy")
    st = core.Stream(base, hold[:1], a.L, a.step, a.dataset)
    n_states = st.n_states if not a.max_states else min(st.n_states, a.max_states)
    grid = ef_grid()
    pols = a.policies.split(",")
    print(f"[hnsw] {a.dataset} base={base.shape} states={n_states} M={a.M} efc={a.efc} grid={grid.size} "
          f"threads={faiss.omp_get_max_threads()}", flush=True)
    lazy, lazy_hi = None, 0
    for i in range(n_states):
        t0 = time.perf_counter()
        lo, hi = st.live_range(i)
        todo = [p for p in pols if not os.path.exists(f"{out}/{p}_s{i:02d}.npz")]
        if "lazy" in pols:                           # the lazy graph must see every insertion, in order
            if lazy is None:
                lazy = build(base[0:hi], a.M, a.efc)     # ids are stream positions (window 0 starts at 0)
                assert lo == 0
            elif hi > lazy_hi:
                lazy.add(np.ascontiguousarray(base[lazy_hi:hi]))
            lazy_hi = hi
        if not todo:
            continue
        sets = query_sets(holdpos, lo, hi, i, a.seed, 5000, 4000, 3000)
        sets = {k: v for k, v in sets.items() if k in SETS}
        allq = np.unique(np.concatenate(list(sets.values())))
        flat = faiss.IndexFlatL2(base.shape[1])
        flat.add(np.ascontiguousarray(base[lo:hi]))
        Q = np.ascontiguousarray(hold[allq])
        gt = flat.search(Q, K_NN)[1].astype(np.int64) + lo
        del flat
        for p in todo:
            if p == "lazy":
                idx, sel, off = lazy, faiss.IDSelectorRange(int(lo), int(hi)), 0
            else:
                idx, sel, off = build(base[lo:hi], a.M, a.efc), None, lo
            miss, pmiss, ndis = search_tables(idx, Q, gt, grid, sel, off)
            rec = {"grid": grid, "ndis": ndis, "n_live": np.int64(hi - lo), "n_nodes": np.int64(idx.ntotal)}
            for k, ids in sets.items():
                w = np.searchsorted(allq, ids)
                rec[f"{k}_miss"] = miss[w]
                for j in range(len(AUDIT_EF)):
                    rec[f"{k}_pmiss{j}"] = pmiss[j][w]
            path = f"{out}/{p}_s{i:02d}.npz"
            np.savez(path + ".tmp.npz", **rec)
            os.replace(path + ".tmp.npz", path)
            r = 1 - rec["stat_serve_miss"].mean(0) / K_NN
            j = int(np.argmax(r >= 0.9))
            print(f"  s{i:02d} {p:<8} nodes={idx.ntotal} stat: ef@0.9={grid[j]} ndis={ndis[j]:.0f} "
                  f"recall@ef64={r[int(np.searchsorted(grid, 64))]:.4f} max={r[-1]:.4f}", flush=True)
        print(f"  == state {i} {time.perf_counter() - t0:.0f}s", flush=True)
    json.dump({**vars(a), "n_states": n_states, "grid": grid.tolist(), "policies": pols},
              open(f"{out}/meta.json", "w"))
    return n_states, grid, pols


def table(z, key, n_live):
    """Candidates: 0 = exact scan, then efSearch from largest to smallest."""
    miss = z[f"{key}_miss"][:, ::-1]
    n = miss.shape[0]
    zero = np.zeros((n, 1), np.uint8)
    L = np.concatenate([zero, miss], 1)
    return {"L": L, "R": L.mean(0) / K_NN, "cost": np.concatenate([[float(n_live)], z["ndis"][::-1]]),
            "P": [np.concatenate([zero, z[f"{key}_pmiss{j}"][:, ::-1]], 1) for j in range(len(AUDIT_EF))]}


def pick(r, alpha):
    """Largest candidate index with (running-max) risk <= alpha."""
    return max(int(np.searchsorted(np.maximum.accumulate(r), alpha, side="right")) - 1, 0)


def stage2(a, out, n_states, grid, pols):
    efc = np.concatenate([[0], grid[::-1]])           # efSearch of each candidate; 0 = exact scan
    res = {"_meta": {**vars(a), "n_states_used": n_states, "grid": grid.tolist(), "A_LIST": list(A_LIST),
                     "KAPPAS": list(KAPPAS), "N_SEEDS": N_SEEDS, "AUDIT_EF": list(AUDIT_EF)}}
    for p in pols:
        zs = [np.load(f"{out}/{p}_s{i:02d}.npz") for i in range(n_states)]
        nlive = [int(z["n_live"]) for z in zs]
        ai = [int(np.searchsorted(grid, e)) for e in AUDIT_EF]
        for reg in ("stat", "track"):
            tabs = [table(z, f"{reg}_serve", n) for z, n in zip(zs, nlive)]
            Tcal = table(zs[0], f"{reg}_cal", nlive[0])
            ncal = Tcal["L"].shape[0]
            nonmono = [float((np.diff(T["L"].astype(np.int16), axis=1) < 0).any(1).mean()) for T in tabs]
            o = {"_state": {"n_live": nlive, "n_nodes": [int(z["n_nodes"]) for z in zs],
                            "nonmonotone_queries": nonmono,
                            "audit_cost": [[float(z["ndis"][j]) for j in ai] for z in zs],
                            "audit_recall": [[float(1 - z[f"{reg}_serve_miss"][:, j].mean() / K_NN) for j in ai]
                                             for z in zs]}}
            for alpha in a.alphas:
                r0 = np.maximum.accumulate((Tcal["L"].sum(0) / K_NN + 1.0) / (ncal + 1.0))
                j0 = pick(r0, alpha)
                jo = [pick(T["R"], alpha) for T in tabs]
                r = {"frozen": {"recall": [float(1 - T["R"][j0]) for T in tabs],
                                "cost": [float(T["cost"][j0]) for T in tabs],
                                "probes": [float(efc[j0])] * n_states},
                     "oracle": {"recall": [float(1 - T["R"][j]) for T, j in zip(tabs, jo)],
                                "cost": [float(T["cost"][j]) for T, j in zip(tabs, jo)],
                                "probes": [float(efc[j]) for j in jo]}}
                pool = np.concatenate([Tcal["L"], tabs[0]["L"]]).astype(np.int64)
                rng = np.random.default_rng(123)
                tr = []
                for _ in range(200):
                    perm = rng.permutation(pool.shape[0])
                    js = pick((pool[perm[:ncal]].sum(0) / K_NN + 1.0) / (ncal + 1.0), alpha)
                    tr.append(pool[perm[ncal:], js].mean() / K_NN)
                r["split_check"] = {"mean_test_risk": float(np.mean(tr)), "sd": float(np.std(tr))}
                r["online"] = {}
                for A in A_LIST:
                    risk, cost = run_online(tabs, r0, alpha, A)
                    r["online"][str(A)] = {str(k): summ(risk[:, x], cost[:, x]) for x, k in enumerate(KAPPAS)}
                r["online_mult"] = {}
                for A in A_LIST:
                    risk, cost = run_online(tabs, r0, alpha, A, mult=True)
                    r["online_mult"][str(A)] = {str(k): summ(risk[:, x], cost[:, x]) for x, k in enumerate(KAPPAS)}
                r["proxy"] = {}
                for pj in range(len(AUDIT_EF)):
                    risk, cost = run_online(tabs, r0, alpha, 300, obs="P", pj=pj)
                    r["proxy"][str(pj)] = {str(k): summ(risk[:, x], cost[:, x]) for x, k in enumerate(KAPPAS)}
                o[str(alpha)] = {"fixed": r}
                on = r["online_mult"]["300"]["0.01"]
                print(f"  {p} {reg} a={alpha} ef0={efc[j0]} frozen s0={r['frozen']['recall'][0]:.4f} "
                      f"min={min(r['frozen']['recall']):.4f} end={r['frozen']['recall'][-1]:.4f} | online "
                      f"mean={np.mean(on['recall'][1:]):.4f} min={min(on['recall'][1:]):.4f} cost/oracle="
                      f"{np.mean(on['cost'][1:]) / np.mean(r['oracle']['cost'][1:]):.3f} | oracle ef "
                      f"{efc[jo[0]]}->{efc[jo[-1]]} nonmono={max(nonmono):.3f}", flush=True)
            res[f"{p}/{reg}"] = o
    path = f"results/v3/hnsw_{a.dataset}_M{a.M}_seed{a.seed}" + (f"_max{a.max_states}" if a.max_states else "") + ".json"
    json.dump(res, open(path + ".tmp", "w"), default=float)
    os.replace(path + ".tmp", path)
    print("wrote", path, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--L", type=int, default=500_000)
    ap.add_argument("--step", type=int, default=25_000)
    ap.add_argument("--M", type=int, default=16)
    ap.add_argument("--efc", type=int, default=100)
    ap.add_argument("--policies", default="lazy,rebuild")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-states", type=int, default=0)
    ap.add_argument("--alphas", default="0.1,0.05")
    ap.add_argument("--stage2-only", action="store_true", help="recompute the JSON from existing per-state tables")
    a = ap.parse_args()
    a.alphas = [float(x) for x in a.alphas.split(",")]
    out = f"results/v3_hnsw/{a.dataset}_M{a.M}_seed{a.seed}" + (f"_max{a.max_states}" if a.max_states else "")
    os.makedirs(out, exist_ok=True)
    os.makedirs("results/v3", exist_ok=True)
    if a.stage2_only:
        meta = json.load(open(f"{out}/meta.json"))
        n_states, grid, pols = meta["n_states"], np.array(meta["grid"], np.int64), meta["policies"]
    else:
        n_states, grid, pols = stage1(a, out)
    stage2(a, out, n_states, grid, pols)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
