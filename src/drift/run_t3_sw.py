"""Scale-controlled rotating-drift experiment (T3-SW) on MS-Turing-10M.

Uses the BigANN sliding-window runbook for msturing-10M: inserts and deletes keep the live window
at a roughly constant size (~5M) while the distribution rotates (clusters appear and disappear).
This separates drift from growth in index size, which an insert-only trace mixes together. The
b-grid goes up to 256 so b_needed is not censored: we can tell "fails at any budget" apart from
"needs a larger b".

Per checkpoint: apply (insert delta, delete delta); compute exact GT over the current (bounded)
live set (shared across arms, cached); find each arm's smallest b that holds the recall floor.
Reports per-arm floor misses, b_needed and latency. The results apply to bounded-window drift.
"""
from __future__ import annotations
import sys, os, json, time, argparse
import numpy as np, yaml, faiss
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dmetrics import per_region_recall
from arms import make_arm, _faiss_threads

DATA = "data/t3"; FLOOR = 0.90; EF = 64
# C0 = static, no maintenance (lower bound); A1/C3/A2 = incremental re-centering;
# R = full-recluster baseline (rebuild reference); C1 = monolithic HNSW (context for
# partitioned vs not partitioned; not the re-centering reference).
ARMS = ["C0", "A1", "C3", "A2", "R", "C1"]


def read_fbin(path):
    with open(path, "rb") as f:
        n, d = np.fromfile(f, dtype=np.int32, count=2)
        x = np.fromfile(f, dtype=np.float32, count=int(n) * int(d)).reshape(int(n), int(d))
    return np.ascontiguousarray(x), int(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-checkpoints", type=int, default=10)
    ap.add_argument("--qsub", type=int, default=2000)
    ap.add_argument("--index-nlist", type=int, default=250)
    ap.add_argument("--threads", type=int, default=64)
    ap.add_argument("--b-grid", default="48,64,72,80,88,96,104,112,120,128,160,192,256")  # fine steps + high ceiling
    ap.add_argument("--arms", default="C0,A1,C3,A2,R,C1")   # subset filter (e.g. just R)
    ap.add_argument("--r-recluster-every", type=int, default=5)  # R reclusters every N maintain calls (stale in between)
    args = ap.parse_args()
    arms_list = args.arms.split(",")
    B_GRID = [int(x) for x in args.b_grid.split(",")]
    _faiss_threads(args.threads)

    base, d = read_fbin(f"{DATA}/msturing-10M-clustered.fbin")
    queries, _ = read_fbin(f"{DATA}/queries_10K.fbin")
    rb_all = yaml.safe_load(open(f"{DATA}/slidingwindow_runbook.yaml"))
    key = [k for k in rb_all if "msturing" in str(k)][0]
    rb = rb_all[key]; ops = [v for k, v in sorted(((int(k), v) for k, v in rb.items() if str(k).isdigit()))]
    print(f"[T3-SW] base={base.shape} q={queries.shape} key={key} max_pts={rb.get('max_pts')} "
          f"n_ops={len(ops)} b_grid={B_GRID}", flush=True)

    # per-search-checkpoint deltas: (insert_ranges, delete_ranges) since previous search
    cps, ins_cur, del_cur = [], [], []
    for op in ops:
        o = op["operation"]
        if o == "insert": ins_cur.append((op["start"], op["end"]))
        elif o == "delete": del_cur.append((op["start"], op["end"]))
        elif o == "search": cps.append((ins_cur, del_cur)); ins_cur, del_cur = [], []
    # subsample checkpoints (keep cumulative deltas across skipped ones)
    keep = sorted(set(np.linspace(0, len(cps) - 1, args.n_checkpoints).astype(int)))
    merged, ai, ad = [], [], []
    for i, (iv, dv) in enumerate(cps):
        ai += iv; ad += dv
        if i in keep: merged.append((ai, ad)); ai, ad = [], []

    def ids_of(ranges):
        return (np.concatenate([np.arange(s, e, dtype=np.int64) for s, e in ranges])
                if ranges else np.array([], np.int64))

    rng = np.random.default_rng(0); nq = queries.shape[0]
    sub = np.arange(nq) if args.qsub >= nq else np.sort(rng.choice(nq, args.qsub, replace=False))
    Qv = np.ascontiguousarray(queries[sub]); qregion = np.zeros(sub.size, np.int8)

    # live trajectory (bounded window) + shared GT per checkpoint
    os.makedirs("results/t3sw_gt", exist_ok=True)
    live_mask = np.zeros(base.shape[0], bool); deltas, GT, live_sizes = [], [], []
    upd_per_ck = []
    for ck, (iv, dv) in enumerate(merged):
        ii, dd = ids_of(iv), ids_of(dv)
        live_mask[ii] = True; live_mask[dd] = False
        deltas.append((ii, dd)); upd_per_ck.append(int(ii.size + dd.size))
        live = np.where(live_mask)[0].astype(np.int64); live_sizes.append(live.size)
        p = f"results/t3sw_gt/gt_ck{ck:02d}_q{sub.size}.npy"
        if os.path.exists(p): GT.append(np.load(p))
        else:
            t0 = time.perf_counter(); idx = faiss.IndexFlatL2(d); idx.add(np.ascontiguousarray(base[live]))
            _, loc = idx.search(Qv, 10); gt = live[np.clip(loc, 0, live.size - 1)].astype(np.int64)
            np.save(p, gt); GT.append(gt)
            print(f"  ck{ck}: +{ii.size} -{dd.size} -> live={live.size}  GT {time.perf_counter()-t0:.1f}s", flush=True)

    def min_b(arm, gt_sub):
        rec, lat = {}, {}
        for b in B_GRID:
            arm.set_param((EF, b)); t0 = time.perf_counter(); o = arm.search(Qv, 10)
            lat[b] = (time.perf_counter() - t0) / Qv.shape[0]; rec[b] = per_region_recall(o, gt_sub, qregion, 10)["global"]
        hit = [b for b in B_GRID if rec[b] >= FLOOR]
        return ({"b_needed": min(hit), "latency_ms": lat[min(hit)] * 1e3, "recall": rec[min(hit)]}
                if hit else {"b_needed": None, "latency_ms": lat[B_GRID[-1]] * 1e3, "recall_at_bmax": rec[B_GRID[-1]]})

    # merge into existing JSON if running a subset (e.g. just R), so other arms are preserved
    out = {}
    jpath = "results/t3sw_msturing.json"
    if set(arms_list) != set(ARMS) and os.path.exists(jpath):
        out = json.load(open(jpath))
    out.update({"max_live": int(max(live_sizes)), "live_sizes": live_sizes})
    init_ins, _ = deltas[0]
    for arm_name in arms_list:
        c1_M = 48 if arm_name == "C1" else 16
        re = (max(live_sizes) // 2) if arm_name == "C1" else None
        rce = args.r_recluster_every if arm_name == "R" else 1
        arm = make_arm(arm_name, base, init_ins, regions=None, nlist=args.index_nlist, b=8, ef=EF,
                       rebuild_every=re, threads=args.threads, index_seed=0, c1_M=c1_M,
                       recluster_every=rce)
        traj = []
        for ck in range(len(merged)):
            if ck > 0:
                ii, dd = deltas[ck]; arm.ingest(ii); arm.remove(dd); arm.maybe_maintain()
            mb = min_b(arm, GT[ck]); st = arm.maintenance_stats()
            traj.append({"ck": ck, "live": live_sizes[ck], "nlist": len(getattr(arm, "leaves", [1])),
                         "b_needed": mb.get("b_needed"), "latency_ms": mb["latency_ms"],
                         "recall": mb.get("recall", mb.get("recall_at_bmax")),
                         "cum_regen_s": float(st.get("regen_s", 0.0))})
            print(f"  [{arm_name}] ck{ck} live={live_sizes[ck]} b_needed={mb.get('b_needed')} "
                  f"lat={mb['latency_ms']:.2f}ms rec={traj[-1]['recall']:.3f} nlist={traj[-1]['nlist']}", flush=True)
        bn = [t["b_needed"] for t in traj if t["b_needed"]]
        total_regen = float(traj[-1]["cum_regen_s"])
        # mean per-query latency (s) at the b each checkpoint needed (query cost proxy at matched recall)
        lats = [t["latency_ms"] / 1e3 for t in traj if t["b_needed"]]
        pq = float(np.mean(lats)) if lats else float(np.mean([t["latency_ms"] / 1e3 for t in traj]))
        total_updates = int(sum(upd_per_ck))
        # TCO(update_rate u) = regen + query-weighted query time; total_queries = total_updates / u
        urates = yaml.safe_load(open("recipes.yaml"))["drift"]["update_rate_grid"]
        tco = {str(u): total_regen + (total_updates / u) * pq for u in urates}
        out[arm_name] = {"b_needed_med": float(np.median(bn)) if bn else None,
                         "floor_misses": sum(1 for t in traj if t["b_needed"] is None),
                         "nlist_final": traj[-1]["nlist"], "total_regen_s": total_regen,
                         "per_query_s_at_floor": pq, "total_updates": total_updates,
                         "tco_vs_update_rate": tco, "trajectory": traj}
        print(f"  == {arm_name}: misses={out[arm_name]['floor_misses']}/{len(merged)} "
              f"b_med={out[arm_name]['b_needed_med']} regen={total_regen:.1f}s pq={pq*1e3:.2f}ms "
              f"nlist->{traj[-1]['nlist']} | TCO(u=1)={tco['1.0']:.0f}s TCO(u=16)={tco['16.0']:.0f}s")
    json.dump(out, open("results/t3sw_msturing.json", "w"), indent=2, default=float)
    # TCO table: incremental re-centering (A1/C3/A2) vs rebuild (R, C1) vs static (C0)
    print("\n== three-way TCO (regen + query-weighted) vs update_rate — incremental vs rebuild vs static ==")
    urates = yaml.safe_load(open("recipes.yaml"))["drift"]["update_rate_grid"]
    print("  arm  | regen_s | " + " ".join(f"u={u}" for u in urates))
    label = {"C0": "static/floor", "A1": "incr-recenter", "C3": "incr-card", "A2": "incr-flat",
             "R": "FULL-RECLUSTER(ref)", "C1": "monolithic(ctx)"}
    for a in ["C0", "A1", "C3", "A2", "R", "C1"]:
        if a in out:
            r = out[a]; print(f"  {a:>4} {label[a]:>20} | regen={r['total_regen_s']:7.0f}s | " +
                               " ".join(f"u{u}:{r['tco_vs_update_rate'][str(u)]:.0f}" for u in urates))
    print("  VERDICT TEST: pocket real only if A1 TCO < R TCO (cheap incremental ~ rebuild quality "
          "at lower cost), not just A1<C0 on b.")
    print(f"\nlive window: {min(live_sizes)}..{max(live_sizes)} (scale ~constant in windowed phase)")
    print("wrote results/t3sw_msturing.json")


if __name__ == "__main__":
    main()
