"""v3 stage 1: per-query probing profiles over a drifting stream.

Purpose
  For flat cells, what a query gets from probing its g nearest cells is decided by routing: the
  number of its true neighbours whose cell has centroid-rank >= g is exactly the number it misses.
  This script records, for every stream state, index policy and query, that miss count on a grid
  of probe counts, together with the quantities a stopping rule may look at (centroid distances,
  vectors scanned, k-th result distance after the first cells). Every calibration experiment in
  calib.py is then an exact replay on these arrays; no search is timed.

argv   --dataset sift_cluh --nlist 1024 --L 500000 --step 25000 --policies static,locallloyd,recluster
       --seed 0 [--max-states N] [--n-serve 5000 --n-fresh 4000 --n-cal 3000]
in     $V2_DATA/<dataset>_{base,hold,holdpos}.npy   (make_holdout.py)
out    results/v3_prof/<dataset>_nl<K>_seed<s>/<policy>_s<state>.npz, meta.json
       per regime r in {stat, track} and set in {serve, fresh, cal(state 0 only)}:
         <r>_<set>_miss   (n,|G|) uint8   true neighbours (of k=10) NOT found after g cells
         <r>_<set>_dlast  (n,|G|) float32 distance to the g-th nearest centroid
         <r>_<set>_dnext  (n,|G|) float32 distance to the (g+1)-th nearest centroid (inf at g=K)
         <r>_<set>_cum    (n,|G|) int32   vectors scanned after g cells
         <r>_<set>_rk     (n,|G|) float32 distance to the k-th result after g cells (nan: fewer than
                                          k results). Exact from a real IVF-flat search for g <= 16 and
                                          from the exact top-1000 neighbours beyond; where fewer than k
                                          of the top-1000 lie in the first g cells the last exact value
                                          (an upper bound) is carried forward and counted in rk_censored.
         <r>_<set>_pmiss<j> (n,|G|) uint8 "proxy audit" miss count: of the k results that a deeper
                                          search over audit_g[j] cells returns, how many are NOT found
                                          after g cells (what a system that audits with a deep probe
                                          instead of a brute-force scan would observe)
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time
import numpy as np
import faiss

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "v2"))
import core
import methods as M

K_NN = 10
K_TOP = 1000        # exact neighbours kept per query to reconstruct the k-th result distance
G_IVF = 16          # probe counts up to this are searched for real


def probe_grid(nlist):
    """Probe counts at which a rule may stop: every integer to 64, then 3% geometric steps."""
    g = list(range(1, min(64, nlist) + 1))
    x = 64.0
    while x < nlist:
        x *= 1.03
        g.append(int(round(x)))
    return np.unique(np.clip(np.array(g, np.int64), 1, nlist))


def query_sets(holdpos, lo, hi, state, seed, n_serve, n_fresh, n_cal):
    """Disjoint query-id sets for one state. stat: from all held-out; track: held-out now live."""
    out = {}
    for r, pool in (("stat", np.arange(holdpos.size)),
                    ("track", np.flatnonzero((holdpos >= lo) & (holdpos < hi)))):
        rng = np.random.default_rng([seed, state, 0 if r == "stat" else 1])
        need = n_serve + n_fresh + (n_cal if state == 0 else 0)
        assert pool.size >= need, f"{r}: pool {pool.size} < {need}"
        pick = rng.choice(pool, need, replace=False)
        out[f"{r}_serve"] = pick[:n_serve]
        out[f"{r}_fresh"] = pick[n_serve:n_serve + n_fresh]
        if state == 0:
            out[f"{r}_cal"] = pick[n_serve + n_fresh:]
    return out


def exact_gt(base, lo, hi, Q):
    """Exact top-K_TOP neighbours: ids (global) and L2 distances, ascending."""
    idx = faiss.IndexFlatL2(base.shape[1])
    idx.add(np.ascontiguousarray(base[lo:hi]))
    D, loc = idx.search(np.ascontiguousarray(Q), K_TOP)
    return (loc + lo).astype(np.int64), np.sqrt(np.maximum(D, 0)).astype(np.float32)


def kth_after(part, Q, probes=tuple(range(1, G_IVF + 1))):
    """(n, len(probes)) distance to the k-th result after probing g cells (a real IVF-flat search)."""
    d = part.d
    quant = faiss.IndexFlatL2(d)
    quant.add(np.ascontiguousarray(part.cent))
    ivf = faiss.IndexIVFFlat(quant, d, part.nlist)
    ivf.is_trained = True
    x = np.ascontiguousarray(part.live(), dtype=np.float32)
    ids = np.arange(part.lo, part.hi, dtype=np.int64)
    asg = np.ascontiguousarray(part.live_assign().astype(np.int64))
    ivf.add_core(x.shape[0], faiss.swig_ptr(x), faiss.swig_ptr(ids), faiss.swig_ptr(asg))
    out = []
    for nb in probes:
        ivf.nprobe = nb
        D, _ = ivf.search(np.ascontiguousarray(Q), K_NN)
        r = D[:, K_NN - 1].astype(np.float64)
        r[r > 1e30] = np.nan
        out.append(np.sqrt(r).astype(np.float32))
    return np.stack(out, 1)


def audit_depths(grid, nlist):
    """Grid indices of the proxy-audit probe counts: about K/16, K/8 and K/4 cells."""
    return [int(np.argmin(np.abs(grid - nlist / f))) for f in (16, 8, 4)]


def profile(part, Q, gt, gd, rk_ivf, grid, bs=500):
    """gt, gd: exact top-K_TOP ids / distances; rk_ivf: (n, G_IVF) from kth_after."""
    nl, n = part.nlist, Q.shape[0]
    cq = faiss.IndexFlatL2(part.d)
    cq.add(np.ascontiguousarray(part.cent))
    sizes = part.sizes()
    gi = grid - 1
    miss = np.empty((n, grid.size), np.uint8)
    dlast = np.empty((n, grid.size), np.float32)
    dnext = np.empty((n, grid.size), np.float32)
    cum = np.empty((n, grid.size), np.int32)
    rk = np.empty((n, grid.size), np.float32)
    aidx = audit_depths(grid, nl)
    pmiss = [np.empty((n, grid.size), np.uint8) for _ in aidx]
    censored = 0
    small = grid <= G_IVF
    for s in range(0, n, bs):
        e = min(n, s + bs)
        D, order = cq.search(np.ascontiguousarray(Q[s:e]), nl)
        m = e - s
        ar = np.arange(m)[:, None]
        rank = np.empty((m, nl), np.int32)
        rank[ar, order] = np.arange(nl, dtype=np.int32)[None, :]
        gcell = part.assign[gt[s:e]]
        assert (gcell >= 0).all(), "ground-truth neighbour is not live in the partition"
        trank = rank[ar, gcell]                                        # (m,K_TOP) 0-based centroid rank
        miss[s:e] = (trank[:, :K_NN, None] >= grid[None, None, :]).sum(1)
        # k-th result distance after g cells: the K_NN-th (in distance order) of the exact top
        # neighbours lying in the first g cells, if that many are there
        inside = np.cumsum(trank[:, :, None] < grid[None, None, :], axis=1, dtype=np.int16)
        has = inside[:, -1, :] >= K_NN
        first = (inside >= K_NN).argmax(1)                              # (m,|G|) index into top list
        r = np.where(has, gd[s:e][ar, first], np.nan).astype(np.float32)
        r[:, small] = rk_ivf[s:e][:, grid[small] - 1]
        for j in np.flatnonzero(~small):                                # carry an upper bound forward
            bad = np.isnan(r[:, j])
            censored += int(bad.sum())
            r[bad, j] = r[bad, j - 1]
        rk[s:e] = r
        for pm, ja in zip(pmiss, aidx):
            sel = trank < grid[ja]                                      # top-list members the deep search sees
            pos = np.argsort(~sel, axis=1, kind="stable")[:, :K_NN]     # its k results, in distance order
            pr, ok = trank[ar, pos], sel[ar, pos]
            pm[s:e] = ((pr[:, :, None] >= grid[None, None, :]) & ok[:, :, None]).sum(1)
        D = np.sqrt(np.maximum(D, 0))
        dlast[s:e] = D[:, gi]
        dnext[s:e] = np.concatenate([D[:, 1:], np.full((m, 1), np.inf, np.float32)], 1)[:, gi]
        cum[s:e] = np.cumsum(sizes[order], axis=1)[:, gi]
    return miss, dlast, dnext, cum, rk, censored, pmiss


def make(name, base, lo, hi, nlist, seed):
    if name == "static":
        return M.Static(base, lo, hi, nlist, seed=seed)
    if name == "recluster":
        return M.Recluster(base, lo, hi, nlist, every=1, seed=seed)
    if name == "locallloyd":
        return M.LocalLloyd(base, lo, hi, nlist, seed=seed)
    raise KeyError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--nlist", type=int, default=1024)
    ap.add_argument("--L", type=int, default=500_000)
    ap.add_argument("--step", type=int, default=25_000)
    ap.add_argument("--policies", default="static,locallloyd,recluster")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-states", type=int, default=0)
    ap.add_argument("--n-serve", type=int, default=5000)
    ap.add_argument("--n-fresh", type=int, default=4000)
    ap.add_argument("--n-cal", type=int, default=3000)
    a = ap.parse_args()
    root = os.environ.get("V2_DATA", "data_v2")
    base = np.load(f"{root}/{a.dataset}_base.npy")
    hold = np.load(f"{root}/{a.dataset}_hold.npy")
    holdpos = np.load(f"{root}/{a.dataset}_holdpos.npy")
    st = core.Stream(base, hold[:1], a.L, a.step, a.dataset)
    n_states = st.n_states if not a.max_states else min(st.n_states, a.max_states)
    grid = probe_grid(a.nlist)
    out = f"results/v3_prof/{a.dataset}_nl{a.nlist}_seed{a.seed}"
    os.makedirs(out, exist_ok=True)
    pols = a.policies.split(",")
    print(f"[v3] {a.dataset} base={base.shape} hold={hold.shape} states={n_states} K={a.nlist} "
          f"grid={grid.size} threads={core.THREADS}", flush=True)
    lo, hi = st.live_range(0)
    w0 = base[lo:hi]
    diag = float(np.sqrt(((w0.max(0) - w0.min(0)).astype(np.float64) ** 2).sum()))
    parts = {p: make(p, base, lo, hi, a.nlist, a.seed) for p in pols}
    for i in range(n_states):
        t0 = time.perf_counter()
        lo, hi = st.live_range(i)
        sets = query_sets(holdpos, lo, hi, i, a.seed, a.n_serve, a.n_fresh, a.n_cal)
        allq = np.unique(np.concatenate(list(sets.values())))
        gt_all, gd_all = exact_gt(base, lo, hi, hold[allq])
        where = {k: np.searchsorted(allq, v) for k, v in sets.items()}
        t_gt = time.perf_counter() - t0
        for p in pols:
            part = parts[p]
            if i > 0:
                ins, dele = st.delta(i)
                part.advance(ins, dele)
                part.maintain(i)
            path = f"{out}/{p}_s{i:02d}.npz"
            if os.path.exists(path):
                continue
            rk_ivf = kth_after(part, hold[allq])
            rec = {"grid": grid, "nlist": np.int64(part.nlist), "n_live": np.int64(hi - lo),
                   "sizes": part.sizes().astype(np.int32)}
            cens = 0
            for k, ids in sets.items():
                w = where[k]
                miss, dlast, dnext, cum, rk, c, pmiss = profile(part, hold[ids], gt_all[w], gd_all[w],
                                                                rk_ivf[w], grid)
                cens += c
                rec.update({f"{k}_pmiss{j}": pm for j, pm in enumerate(pmiss)})
                rec.update({f"{k}_miss": miss, f"{k}_dlast": dlast, f"{k}_dnext": dnext,
                            f"{k}_cum": cum, f"{k}_rk": rk, f"{k}_qid": ids.astype(np.int32)})
            rec["rk_censored"] = np.int64(cens)
            rec["audit_gidx"] = np.array(audit_depths(grid, part.nlist), np.int64)
            np.savez(path + ".tmp.npz", **rec)
            os.replace(path + ".tmp.npz", path)
            sv = rec["stat_serve_miss"]
            j = int(np.searchsorted(sv.mean(0) / K_NN <= 0.1, True))
            print(f"  s{i:02d} {p:<10} stat: grid-b@0.9={grid[min(j, grid.size - 1)]} "
                  f"cv={part.sizes().std() / part.sizes().mean():.2f} rk_censored={cens}", flush=True)
        print(f"  == state {i} gt {t_gt:.0f}s total {time.perf_counter() - t0:.0f}s", flush=True)
    json.dump({**vars(a), "n_states": n_states, "grid": grid.tolist(), "policies": pols,
               "bbox_diag": diag},
              open(f"{out}/meta.json", "w"))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
