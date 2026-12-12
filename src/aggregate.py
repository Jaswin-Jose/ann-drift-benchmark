"""Aggregate per-seed sweep results into a Pareto plot, paired t-tests and a pass/fail check.

Reads results/sweep_<dataset>_seed*.json. For each seed and method, builds the recall-vs-QPS
frontier and interpolates QPS at target recalls {0.85,0.90,0.95,0.99}. Compares hybrid vs flat
HNSW (and vs IVF-PQ) with a paired t-test across seeds (paired by seed), Holm-corrected across
targets. Then checks whether the hybrid is within ~10% QPS of flat HNSW at equal recall
(the "GATE1" entry in the output JSON).
"""
from __future__ import annotations
import sys, os, json, glob, argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stats import qps_at_recall, paired_ttest
from plot import plot_frontiers

TARGETS = [0.85, 0.90, 0.95, 0.99]
GATE_TARGETS = [0.90, 0.95]      # recall levels at which the hybrid-vs-HNSW QPS check is made
GATE_QPS_FRACTION = 0.90          # "within ~10% QPS of flat HNSW"


def holm(pvals):
    """Holm-Bonferroni corrected p-values."""
    idx = np.argsort(pvals); n = len(pvals); out = np.empty(n)
    running = 0.0
    for rank, i in enumerate(idx):
        val = (n - rank) * pvals[i]
        running = max(running, val)
        out[i] = min(running, 1.0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="sift1m")
    ap.add_argument("--results", default="results")
    args = ap.parse_args()
    files = sorted(glob.glob(os.path.join(args.results, f"sweep_{args.dataset}_seed*.json")))
    if not files:
        print(f"no sweep files for {args.dataset} in {args.results}"); return 1
    seeds = {}
    for fn in files:
        d = json.load(open(fn)); seeds[d["seed"]] = d["points"]
    seed_ids = sorted(seeds)
    print(f"{args.dataset}: {len(seed_ids)} seeds {seed_ids}")

    methods = ["hnsw", "ivfpq", "hybrid"]
    # per-seed interpolated qps at each target recall
    qmat = {meth: {t: [] for t in TARGETS} for meth in methods}
    for sd in seed_ids:
        pts = seeds[sd]
        for meth in methods:
            mp = [p for p in pts if p["method"] == meth]
            for t in TARGETS:
                q = qps_at_recall(mp, t)
                qmat[meth][t].append(q)

    # aggregate + paired tests vs hnsw
    summary = {"dataset": args.dataset, "seeds": seed_ids, "targets": {}}
    raw_p_hyb, raw_p_keys = [], []
    for t in TARGETS:
        row = {}
        for meth in methods:
            vals = [v for v in qmat[meth][t] if v is not None]
            row[meth] = {"qps_mean": float(np.mean(vals)) if vals else None,
                         "qps_std": float(np.std(vals)) if vals else None,
                         "n": len(vals)}
        # paired hybrid vs hnsw (only seeds where both defined)
        pair = [(h, y) for h, y in zip(qmat["hybrid"][t], qmat["hnsw"][t])
                if h is not None and y is not None]
        if len(pair) >= 2:
            hy = [p[0] for p in pair]; hn = [p[1] for p in pair]
            tt, pp, md = paired_ttest(hy, hn)
            ratio = float(np.mean(hy) / np.mean(hn))
            row["hybrid_vs_hnsw"] = {"qps_ratio": ratio, "t": tt, "p_raw": pp,
                                     "mean_diff_qps": md, "n_pairs": len(pair)}
            raw_p_hyb.append(pp); raw_p_keys.append(t)
        # paired hybrid vs ivfpq
        pair2 = [(h, y) for h, y in zip(qmat["hybrid"][t], qmat["ivfpq"][t])
                 if h is not None and y is not None]
        if len(pair2) >= 2:
            hy = [p[0] for p in pair2]; iv = [p[1] for p in pair2]
            tt, pp, md = paired_ttest(hy, iv)
            row["hybrid_vs_ivfpq"] = {"qps_ratio": float(np.mean(hy)/np.mean(iv)),
                                      "t": tt, "p_raw": pp, "n_pairs": len(pair2)}
        summary["targets"][t] = row

    # Holm correction across targets for hybrid-vs-hnsw
    if raw_p_hyb:
        hp = holm(raw_p_hyb)
        for t, pc in zip(raw_p_keys, hp):
            summary["targets"][t]["hybrid_vs_hnsw"]["p_holm"] = float(pc)

    # ---- pass/fail: hybrid within 10% QPS of HNSW at the GATE_TARGETS recalls ----
    gate = {}
    pass_flags = []
    for t in GATE_TARGETS:
        hv = summary["targets"].get(t, {}).get("hybrid_vs_hnsw")
        if hv and hv.get("qps_ratio") is not None:
            ok = hv["qps_ratio"] >= GATE_QPS_FRACTION
            gate[f"recall_{t}"] = {"qps_ratio_hybrid_over_hnsw": hv["qps_ratio"],
                                   "within_10pct": ok, "p_holm": hv.get("p_holm")}
            pass_flags.append(ok)
    gate_passed = bool(pass_flags) and all(pass_flags)
    summary["GATE1"] = {"criterion": "hybrid within ~10% QPS of flat HNSW at equal recall@10",
                        "by_recall": gate, "PASSED": gate_passed}

    # ---- build/tuning time + memory, reported alongside QPS ----
    def med(xs):
        xs = [x for x in xs if x is not None]
        return float(np.median(xs)) if xs else None
    build = {}
    for meth in methods:
        allpts = [p for sd in seed_ids for p in seeds[sd] if p["method"] == meth]
        if meth == "hybrid":
            byleaf = {}
            for ls in sorted({p.get("leaf_size") for p in allpts if p.get("leaf_size")}):
                lp = [p for p in allpts if p.get("leaf_size") == ls]
                byleaf[ls] = {"build_time_s_med": med([p.get("build_time_s") for p in lp]),
                              "build_router_s_med": med([p.get("build_router_s") for p in lp]),
                              "build_leaves_s_med": med([p.get("build_leaves_s") for p in lp]),
                              "bytes_per_vec": med([p.get("bytes_per_vec") for p in lp]),
                              "nlist": (lp[0].get("nlist") if lp else None)}
            build[meth] = byleaf
        else:
            build[meth] = {"build_time_s_med": med([p.get("build_time_s") for p in allpts]),
                           "bytes_per_vec": med([p.get("bytes_per_vec") for p in allpts])}
    summary["build_memory"] = build

    with open(os.path.join(args.results, f"aggregate_{args.dataset}.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)

    # ---- Pareto plot (pool all points across seeds) ----
    pooled = {meth: [p for sd in seed_ids for p in seeds[sd] if p["method"] == meth]
              for meth in methods}
    plot_frontiers(pooled, f"{args.dataset}: recall@10 vs QPS (S5, {len(seed_ids)} seeds)",
                   os.path.join(args.results, f"pareto_{args.dataset}.png"))

    # ---- print ----
    print(f"\n== Gate-1 aggregate :: {args.dataset} ==")
    for t in TARGETS:
        r = summary["targets"][t]
        line = f"  recall@10={t:.2f}: "
        for meth in methods:
            mm = r[meth]
            line += f"{meth} qps={mm['qps_mean']:.0f}±{mm['qps_std']:.0f} " if mm['qps_mean'] else f"{meth} qps=NA "
        hv = r.get("hybrid_vs_hnsw")
        if hv:
            line += f"| hyb/hnsw={hv['qps_ratio']:.3f} p_holm={hv.get('p_holm','?')}"
        print(line)
    print("\n  build/tuning time + memory (median across seeds):")
    for meth in methods:
        b = build[meth]
        if meth == "hybrid":
            for ls, bb in b.items():
                print(f"    hybrid leaf={ls} (nlist={bb['nlist']}): build={bb['build_time_s_med']:.1f}s "
                      f"(router {bb['build_router_s_med']:.1f}s + leaves {bb['build_leaves_s_med']:.1f}s), "
                      f"{bb['bytes_per_vec']:.0f} B/vec")
        else:
            print(f"    {meth}: build={b['build_time_s_med']:.1f}s, {b['bytes_per_vec']:.0f} B/vec")
    print(f"\n  >>> GATE 1 ({args.dataset}): {'PASSED' if gate_passed else 'FAILED'} <<<")
    print(f"      {json.dumps(gate, default=float)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
