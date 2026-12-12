"""Robustness check for the per-query latency (pq) comparison of A1 (incremental re-centering)
and R (full-recluster baseline) on the rotating window.

The pq gap between A1 and R is small. A single-seed measurement on a shared cluster can't
separate it from noise caused by other jobs, and b_needed (which does not depend on machine
load) shows no difference between the two. This script tests the gap in two ways:

  1. Multiple seeds: build C0/A1/R through the SW drift loop at seeds 0,1,2; record b_needed, pq (mean
     per-ckpt latency at b_needed), regen per seed -> pq mean+-std and b_needed variance.
  2. Interleaved micro-benchmark: keep A1 and R (seed 0, final state) and alternate timed searches
     (A1,R,A1,R,... at b=64) so both see the same instantaneous server load -> matched-load paired
     pq comparison. Sequential per-arm timing drifts with load; interleaving removes that.

b_needed is the primary metric because it does not depend on machine load. Latency and TCO do,
so they are secondary.
"""
from __future__ import annotations
import sys, os, json, time
import numpy as np, yaml, faiss
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dmetrics import per_region_recall
from arms import make_arm, _faiss_threads

DATA = "data/t3"; FLOOR = 0.90; EF = 64; NCK = 10; QSUB = 2000; NLIST = 250; THREADS = 64
B_GRID = [64, 72, 80, 96, 112]; SEEDS = [0, 1, 2]; RCE = 5; INTERLEAVE_REPS = 40


def read_fbin(path):
    with open(path, "rb") as f:
        n, d = np.fromfile(f, dtype=np.int32, count=2)
        x = np.fromfile(f, dtype=np.float32, count=int(n) * int(d)).reshape(int(n), int(d))
    return np.ascontiguousarray(x), int(d)


def build_trace(base, queries, d):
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
    rng = np.random.default_rng(0); nq = queries.shape[0]
    sub = np.arange(nq) if QSUB >= nq else np.sort(rng.choice(nq, QSUB, replace=False))
    Qv = np.ascontiguousarray(queries[sub]); qreg = np.zeros(sub.size, np.int8)
    live_mask = np.zeros(base.shape[0], bool); deltas, GT, live_sizes, upd = [], [], [], []
    os.makedirs("results/t3sw_gt", exist_ok=True)
    for ck, (iv, dv) in enumerate(merged):
        ii, dd = ids_of(iv), ids_of(dv); live_mask[ii] = True; live_mask[dd] = False
        deltas.append((ii, dd)); upd.append(int(ii.size + dd.size))
        live = np.where(live_mask)[0].astype(np.int64); live_sizes.append(live.size)
        p = f"results/t3sw_gt/gt_ck{ck:02d}_q{sub.size}.npy"
        if os.path.exists(p): GT.append(np.load(p))
        else:
            idx = faiss.IndexFlatL2(d); idx.add(np.ascontiguousarray(base[live]))
            _, loc = idx.search(Qv, 10); GT.append(live[np.clip(loc, 0, live.size - 1)].astype(np.int64)); np.save(p, GT[-1])
    return merged, deltas, GT, live_sizes, upd, Qv, qreg


def min_b(arm, gt, Qv, qreg):
    rec, lat = {}, {}
    for b in B_GRID:
        arm.set_param((EF, b)); t0 = time.perf_counter(); o = arm.search(Qv, 10)
        lat[b] = (time.perf_counter() - t0) / Qv.shape[0]; rec[b] = per_region_recall(o, gt, qreg, 10)["global"]
    hit = [b for b in B_GRID if rec[b] >= FLOOR]
    b = min(hit) if hit else None
    return (b, (lat[b] if b else lat[B_GRID[-1]]) * 1e3, rec[b] if b else rec[B_GRID[-1]])


def main():
    _faiss_threads(THREADS)
    base, d = read_fbin(f"{DATA}/msturing-10M-clustered.fbin")
    queries, _ = read_fbin(f"{DATA}/queries_10K.fbin")
    merged, deltas, GT, live_sizes, upd, Qv, qreg = build_trace(base, queries, d)
    init_ins, _ = deltas[0]
    print(f"[ROBUST] arms=C0,A1,R seeds={SEEDS} b_grid={B_GRID} nck={len(merged)} live~{max(live_sizes)}", flush=True)

    out = {"seeds": SEEDS, "arms": {}}
    keep_for_interleave = {}
    for arm_name in ["C0", "A1", "R"]:
        per_seed = []
        for sd in SEEDS:
            rce = RCE if arm_name == "R" else 1
            arm = make_arm(arm_name, base, init_ins, regions=None, nlist=NLIST, b=8, ef=EF,
                           rebuild_every=None, threads=THREADS, index_seed=sd, c1_M=16, recluster_every=rce)
            bns, lats, recs = [], [], []
            for ck in range(len(merged)):
                if ck > 0:
                    ii, dd = deltas[ck]; arm.ingest(ii); arm.remove(dd); arm.maybe_maintain()
                b, lat, rec = min_b(arm, GT[ck], Qv, qreg); bns.append(b); lats.append(lat / 1e3); recs.append(rec)
            regen = float(arm.maintenance_stats().get("regen_s", 0.0))
            okb = [b for b in bns if b]; oklat = [lats[i] for i, b in enumerate(bns) if b]
            ps = {"seed": sd, "b_needed": bns, "b_med": float(np.median(okb)) if okb else None,
                  "misses": sum(1 for b in bns if b is None), "regen_s": regen,
                  "pq_s": float(np.mean(oklat)) if oklat else float(np.mean(lats))}
            per_seed.append(ps)
            print(f"  [{arm_name} seed{sd}] b_med={ps['b_med']} misses={ps['misses']} regen={regen:.0f}s pq={ps['pq_s']*1e3:.3f}ms", flush=True)
            if sd == 0 and arm_name in ("A1", "R"): keep_for_interleave[arm_name] = arm
        pqs = [p["pq_s"] for p in per_seed]; bmeds = [p["b_med"] for p in per_seed if p["b_med"]]
        out["arms"][arm_name] = {"per_seed": per_seed,
                                 "pq_mean_s": float(np.mean(pqs)), "pq_std_s": float(np.std(pqs)),
                                 "b_med_mean": float(np.mean(bmeds)) if bmeds else None,
                                 "regen_mean_s": float(np.mean([p["regen_s"] for p in per_seed]))}
        m = out["arms"][arm_name]
        print(f"  == {arm_name}: pq={m['pq_mean_s']*1e3:.3f}+-{m['pq_std_s']*1e3:.3f}ms  b_med~{m['b_med_mean']}  regen~{m['regen_mean_s']:.0f}s", flush=True)

    # Interleaved matched-load micro-benchmark: alternate A1,R searches at b=64 so both see same load
    print("\n[INTERLEAVE] A1 vs R, alternating timed searches at b=64 (matched instantaneous load)...", flush=True)
    A1, R = keep_for_interleave["A1"], keep_for_interleave["R"]
    A1.set_param((EF, 64)); R.set_param((EF, 64))
    A1.search(Qv, 10); R.search(Qv, 10)  # warm
    la, lr = [], []
    for _ in range(INTERLEAVE_REPS):
        t0 = time.perf_counter(); A1.search(Qv, 10); la.append((time.perf_counter() - t0) / Qv.shape[0])
        t0 = time.perf_counter(); R.search(Qv, 10); lr.append((time.perf_counter() - t0) / Qv.shape[0])
    la, lr = np.array(la), np.array(lr); diff = la - lr  # >0 => R faster
    out["interleave"] = {"reps": INTERLEAVE_REPS, "b": 64,
                         "pq_A1_ms": float(la.mean() * 1e3), "pq_A1_std_ms": float(la.std() * 1e3),
                         "pq_R_ms": float(lr.mean() * 1e3), "pq_R_std_ms": float(lr.std() * 1e3),
                         "paired_diff_ms": float(diff.mean() * 1e3), "paired_diff_std_ms": float(diff.std() * 1e3),
                         "frac_R_faster": float((diff > 0).mean())}
    o = out["interleave"]
    print(f"  A1={o['pq_A1_ms']:.3f}+-{o['pq_A1_std_ms']:.3f}ms  R={o['pq_R_ms']:.3f}+-{o['pq_R_std_ms']:.3f}ms", flush=True)
    print(f"  paired (A1-R)={o['paired_diff_ms']:+.3f}+-{o['paired_diff_std_ms']:.3f}ms  R-faster on {o['frac_R_faster']*100:.0f}% of reps", flush=True)
    gap_survives = (o['paired_diff_ms'] - 2 * o['paired_diff_std_ms']) > 0
    out["gap_survives_matched_load"] = bool(gap_survives)
    print(f"  -> pq_R<pq_A1 survives matched load (2-sigma): {gap_survives}", flush=True)
    json.dump(out, open("results/t3sw_robust.json", "w"), indent=2, default=float)
    print("\nwrote results/t3sw_robust.json")


if __name__ == "__main__":
    main()
