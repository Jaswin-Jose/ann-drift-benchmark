"""Run Quake (OSDI'25, marius-team/quake) on the same scale-controlled MS-Turing-10M
sliding-window trace as the full-recluster baseline R, with the same matched-recall protocol:
build at nlist=250, apply insert+delete deltas per checkpoint, run Quake's adaptive
maintenance, then sweep nprobe to find the smallest hitting recall@10 >= 0.90 against
the shared cached GT (results/t3sw_gt). Report per-checkpoint b_needed (=nprobe),
per-query latency, and cumulative maintenance (regen) wall-time.

CPU build (faiss-cpu substrate, same as our C0/A1/R arms). Metric = L2 (the cached GT
was computed with IndexFlatL2), so recall is directly comparable.
"""
import os, sys, time, json
import numpy as np, yaml, torch
import quake
from quake import QuakeIndex, IndexBuildParams, SearchParams, MaintenancePolicyParams

# Repo-relative paths (run from the repo root, like the other drivers); override
# the data dir with R4_DATA if your datasets live elsewhere.
DATA = os.environ.get("R4_DATA", "data/t3")
GTDIR = "results/t3sw_gt"
FLOOR = 0.90; NCK = 10; QSUB = 2000; NLIST = 250; K = 10
# Quake CPU search is slow, so recall is evaluated on the first QEVAL queries of the same
# cached 2000-query GT (b_needed is not sensitive to the query count). The ascending nprobe
# sweep stops at the first b that holds the floor. This gives the same quantity (smallest b
# reaching the floor) that run_t3_sw.py reports for R.
QEVAL = 500
B_GRID = [48, 64, 72, 80, 88, 96, 104, 112, 120, 128, 160, 192, 256]
NTHREADS = 8


def read_fbin(path):
    with open(path, "rb") as f:
        n, d = np.fromfile(f, dtype=np.int32, count=2)
        x = np.fromfile(f, dtype=np.float32, count=int(n) * int(d)).reshape(int(n), int(d))
    return np.ascontiguousarray(x), int(d)


def build_trace(base_n):
    rb_all = yaml.safe_load(open(f"{DATA}/slidingwindow_runbook.yaml"))
    key = [k for k in rb_all if "msturing" in str(k)][0]; rb = rb_all[key]
    ops = [v for k, v in sorted(((int(k), v) for k, v in rb.items() if str(k).isdigit()))]
    cps, ic, dc = [], [], []
    for op in ops:
        o = op["operation"]
        if o == "insert": ic.append((op["start"], op["end"]))
        elif o == "delete": dc.append((op["start"], op["end"]))
        elif o == "search": cps.append((ic, dc)); ic, dc = [], []
    keep = sorted(set(np.linspace(0, len(cps) - 1, NCK).astype(int)))
    merged, ai, ad = [], [], []
    for i, (iv, dv) in enumerate(cps):
        ai += iv; ad += dv
        if i in keep: merged.append((ai, ad)); ai, ad = [], []
    ids_of = lambda r: (np.concatenate([np.arange(s, e, dtype=np.int64) for s, e in r]) if r else np.array([], np.int64))
    live = np.zeros(base_n, bool); deltas, sizes = [], []
    for iv, dv in merged:
        ii, dd = ids_of(iv), ids_of(dv); live[ii] = True; live[dd] = False
        deltas.append((ii, dd)); sizes.append(int(live.sum()))
    return deltas, sizes


def recall_at_k(ret_ids, gt):
    # ret_ids: [nq,K] returned global ids; gt: [nq,10] true global ids
    hit = 0
    for i in range(gt.shape[0]):
        hit += len(set(ret_ids[i].tolist()) & set(gt[i].tolist()))
    return hit / (gt.shape[0] * gt.shape[1])


def main():
    torch.set_num_threads(NTHREADS)
    base, d = read_fbin(f"{DATA}/msturing-10M-clustered.fbin")
    queries, _ = read_fbin(f"{DATA}/queries_10K.fbin")
    deltas, sizes = build_trace(base.shape[0])
    rng = np.random.default_rng(0); nq = queries.shape[0]
    sub = np.arange(nq) if QSUB >= nq else np.sort(rng.choice(nq, QSUB, replace=False))
    Qv = torch.from_numpy(np.ascontiguousarray(queries[sub][:QEVAL])).float()
    print(f"[QUAKE-T3SW] base={base.shape} q_eval={Qv.shape} (of {sub.size} cached) nck={len(deltas)} live~{max(sizes)} nlist={NLIST}", flush=True)

    GT = []
    for ck in range(len(deltas)):
        p = f"{GTDIR}/gt_ck{ck:02d}_q{sub.size}.npy"
        if not os.path.exists(p):
            print(f"MISSING GT {p} -- abort (must match arm R's shared GT)"); sys.exit(1)
        GT.append(np.load(p)[:QEVAL])  # first QEVAL of the same shared GT

    bp = IndexBuildParams(); bp.nlist = NLIST; bp.metric = "l2"; bp.niter = 5; bp.num_workers = 4
    try: bp.use_gpu = False
    except Exception: pass

    idx = QuakeIndex()
    ii0, _ = deltas[0]
    x0 = torch.from_numpy(np.ascontiguousarray(base[ii0])).float()
    id0 = torch.from_numpy(ii0.astype(np.int64))
    t = time.perf_counter(); idx.build(x0, id0, bp); build_s = time.perf_counter() - t
    print(f"  built ck0 on {ii0.size} vecs in {build_s:.1f}s, nlist={idx.nlist()}", flush=True)
    # turn on Quake's adaptive maintenance (split/merge/recluster)
    try:
        mp = MaintenancePolicyParams()
        idx.initialize_maintenance_policy(mp); maint_on = True
    except Exception as e:
        print("  maintenance policy init failed:", e); maint_on = False

    def min_b(gt):
        # ascending sweep, early-stop at first b holding the floor (= b_needed)
        last_lat = last_rec = None
        for b in B_GRID:
            sp = SearchParams(); sp.k = K; sp.nprobe = int(b)
            sp.num_threads = NTHREADS; sp.batched_scan = False  # batched_scan=True (the default) crashed with heap corruption at this scale
            t0 = time.perf_counter(); r = idx.search(Qv, sp); lat = (time.perf_counter() - t0) / Qv.shape[0]
            ids = r.ids.cpu().numpy() if hasattr(r.ids, "cpu") else np.asarray(r.ids)
            rec = recall_at_k(ids, gt); last_lat, last_rec = lat, rec
            if rec >= FLOOR:
                return b, lat * 1e3, rec
        return None, last_lat * 1e3, last_rec

    regen = 0.0; traj = []
    for ck in range(len(deltas)):
        if ck > 0:
            ii, dd = deltas[ck]
            if ii.size:
                idx.add(torch.from_numpy(np.ascontiguousarray(base[ii])).float(), torch.from_numpy(ii.astype(np.int64)))
            if dd.size:
                idx.remove(torch.from_numpy(dd.astype(np.int64)))
            if maint_on:
                t0 = time.perf_counter()
                try: idx.maintenance()
                except Exception as e: print("  maintenance() err:", e)
                regen += time.perf_counter() - t0
        b, lat, rec = min_b(GT[ck])
        traj.append({"ck": ck, "live": sizes[ck], "nlist": int(idx.nlist()), "b_needed": b,
                     "latency_ms": lat, "recall": rec, "cum_regen_s": regen})
        print(f"  [QUAKE] ck{ck} live={sizes[ck]} nlist={idx.nlist()} b_needed={b} lat={lat:.2f}ms rec={rec:.3f} regen={regen:.1f}s", flush=True)

    bn = [t["b_needed"] for t in traj if t["b_needed"]]
    lats = [t["latency_ms"] / 1e3 for t in traj if t["b_needed"]]
    out = {"arm": "QUAKE", "nlist_final": int(idx.nlist()), "b_needed_med": float(np.median(bn)) if bn else None,
           "floor_misses": sum(1 for t in traj if t["b_needed"] is None),
           "total_regen_s": regen, "per_query_s_at_floor": float(np.mean(lats)) if lats else None,
           "trajectory": traj, "quake_version": getattr(quake, "__version__", "git-main")}
    json.dump(out, open("results/quake_t3sw.json", "w"), indent=2, default=float)
    print(f"\n== QUAKE: b_med={out['b_needed_med']} misses={out['floor_misses']}/{len(deltas)} "
          f"regen={regen:.1f}s pq={(out['per_query_s_at_floor'] or 0)*1e3:.2f}ms nlist->{idx.nlist()}", flush=True)
    print("wrote results/quake_t3sw.json")


if __name__ == "__main__":
    main()
