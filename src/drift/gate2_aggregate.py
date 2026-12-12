"""Aggregate the synthetic-drift runs (results/drift_<dataset>_seed*.json) across seeds.

Computes recall stability per arm, the largest C1 rebuild interval N* that still holds the
recall floor, analytic TCO as a function of update_rate, the A1-vs-A2 comparison (HNSW vs flat
leaves), a preliminary A1-vs-C3 trigger comparison (the main trigger comparison is on the
MS-Turing T3 trace), and whether maintenance ever fired in the drift region R_d. Writes
results/gate2_summary.json and the drift_recall_*.png / drift_tco_*.png plots. ("gate2" in the
file names is just the label of this analysis stage.)
"""
from __future__ import annotations
import sys, os, json, glob, argparse
import numpy as np, yaml
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ARMS = ["A1", "A2", "C3", "C0", "C1"]
N_FRACS = [0.05, 0.10, 0.20, 0.50, 1.0]      # C1 rebuild interval as fraction of total_updates


def load(ds, results):
    out = {}
    for fn in sorted(glob.glob(os.path.join(results, f"drift_{ds}_seed*.json"))):
        d = json.load(open(fn)); out[d["seed"]] = d
    return out


def c1_nstar(c1_arm, total_updates, floor):
    """Pick the largest rebuild interval N whose between-rebuild recall (= accumulate-curve
    recall at staleness N) stays >= floor. Returns (N*_updates, n_rebuilds, recall_at_Nstar)."""
    tr = c1_arm["trajectory"]
    stale = np.array([t["cum_updates"] for t in tr], float)
    rec = np.array([t["recall_global"] for t in tr], float)
    best = None
    for frac in N_FRACS:
        N = frac * total_updates
        r = float(np.interp(N, stale, rec))          # recall just before a rebuild at interval N
        if r >= floor:
            n_re = max(1, int(np.ceil(total_updates / N)))
            if best is None or N > best["N"]:
                best = {"N": N, "frac": frac, "n_rebuilds": n_re, "recall_at_N": r}
    if best is None:                                  # even rebuilding every 5% can't hold floor
        N = N_FRACS[0] * total_updates
        best = {"N": N, "frac": N_FRACS[0], "n_rebuilds": max(1, int(np.ceil(total_updates / N))),
                "recall_at_N": float(np.interp(N, stale, rec)), "infeasible_floor": True}
    return best


def tco_curve(arm_name, arm, total_updates, update_rates, c1_meta=None):
    """TCO(update_rate) = maintenance_s + total_query_s. Maintenance: incremental arms use measured
    total_regen_s; C1 uses n_rebuilds(N*) * rebuild_cost. Query: total_updates/update_rate * per_q."""
    pq = arm["per_query_s_mean"]
    if arm_name == "C1":
        maint = c1_meta["n_rebuilds"] * (arm["rebuild_cost_s"] or 0.0)
    else:
        maint = arm["total_regen_s"]
    out = {}
    for u in update_rates:
        total_q = total_updates / u
        out[u] = {"tco_s": maint + total_q * pq, "maint_s": maint, "query_s": total_q * pq}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--datasets", default="sift1m,gist1m")
    args = ap.parse_args()
    cfg = yaml.safe_load(open("recipes.yaml"))
    floor = cfg["drift"]["tco_recall_floor"]
    urates = cfg["drift"]["update_rate_grid"]
    summary = {"floor": floor, "update_rates": urates, "datasets": {}}

    for ds in args.datasets.split(","):
        seeds = load(ds, args.results)
        if not seeds:
            print(f"no drift results for {ds}"); continue
        sid = sorted(seeds); total_updates = seeds[sid[0]]["total_updates"]
        dssum = {"seeds": sid, "total_updates": total_updates, "arms": {}, "Rd_regen_fired": {}}

        # per-arm aggregation across seeds
        for a in ARMS:
            recs = np.array([[t["recall_global"] for t in seeds[s]["arms"][a]["trajectory"]] for s in sid])
            rec_rd = np.array([[(t["recall_R_d"] or np.nan) for t in seeds[s]["arms"][a]["trajectory"]] for s in sid])
            rec_rq = np.array([[(t["recall_R_q"] or np.nan) for t in seeds[s]["arms"][a]["trajectory"]] for s in sid])
            pq = np.array([seeds[s]["arms"][a]["per_query_s_mean"] for s in sid])
            regen = np.array([seeds[s]["arms"][a]["total_regen_s"] for s in sid])
            rd_regen = np.array([sum(t["per_region_regen_s"].get("R_d", 0.0)
                                     for t in seeds[s]["arms"][a]["trajectory"][-1:]) for s in sid])
            # use cumulative per-region regen from the LAST checkpoint snapshot
            rd_regen = np.array([seeds[s]["arms"][a]["trajectory"][-1]["per_region_regen_s"].get("R_d", 0.0)
                                 for s in sid])
            dssum["arms"][a] = {
                "recall_global_mean": recs.mean(0).round(4).tolist(),
                "recall_global_min": float(recs.min()),
                "recall_global_final_mean": float(recs[:, -1].mean()),
                "recall_Rd_min": float(np.nanmin(rec_rd)), "recall_Rq_min": float(np.nanmin(rec_rq)),
                "per_query_ms_mean": float(pq.mean() * 1e3),
                "total_regen_s_mean": float(regen.mean()),
                "holds_floor": bool(recs.min() >= floor),
                "rebuild_cost_s": (float(np.mean([seeds[s]["arms"][a]["rebuild_cost_s"] for s in sid]))
                                   if a == "C1" else None),
            }
            if a in ("A1", "A2", "C3"):
                dssum["Rd_regen_fired"][a] = {"rd_cum_regen_s_mean": float(rd_regen.mean()),
                                              "fired": bool(rd_regen.mean() > 0)}

        # C1 recall-feasible N*, per seed then mean
        nstars = [c1_nstar(seeds[s]["arms"]["C1"], total_updates, floor) for s in sid]
        dssum["C1_Nstar"] = {"frac_mean": float(np.mean([n["frac"] for n in nstars])),
                             "n_rebuilds_mean": float(np.mean([n["n_rebuilds"] for n in nstars])),
                             "recall_at_N_mean": float(np.mean([n["recall_at_N"] for n in nstars])),
                             "infeasible_any": any(n.get("infeasible_floor") for n in nstars)}

        # TCO curves (mean across seeds), analytic over the update_rate grid
        tco = {a: {u: [] for u in urates} for a in ARMS}
        for s in sid:
            ns = c1_nstar(seeds[s]["arms"]["C1"], total_updates, floor)
            for a in ARMS:
                cv = tco_curve(a, seeds[s]["arms"][a], total_updates, urates,
                               c1_meta=ns if a == "C1" else None)
                for u in urates:
                    tco[a][u].append(cv[u]["tco_s"])
        dssum["tco_vs_update_rate"] = {a: {str(u): {"mean": float(np.mean(tco[a][u])),
                                                     "std": float(np.std(tco[a][u]))}
                                           for u in urates} for a in ARMS}

        # A1 vs A2 (HNSW vs flat leaves) + A1 vs C3 (preliminary trigger comparison)
        def at(a, u):
            return np.array(tco[a][u])
        a1a2 = {}
        for u in urates:
            a1a2[str(u)] = {"A1_tco_mean": float(at("A1", u).mean()),
                            "A2_tco_mean": float(at("A2", u).mean()),
                            "C1_tco_mean": float(at("C1", u).mean()),
                            "A1_le_A2": bool(at("A1", u).mean() <= at("A2", u).mean()),
                            "A1_le_C1": bool(at("A1", u).mean() <= at("C1", u).mean())}
        dssum["A1_vs_A2_vs_C1_byTCO"] = a1a2
        dssum["A1_vs_C3_PREVIEW_note"] = ("SENSITIVITY PREVIEW only — the drift-vs-cardinality "
                                          "trigger verdict is pre-registered on the REAL T3 trace (§4.3).")
        dssum["A1_vs_C3_recall_min"] = {"A1": dssum["arms"]["A1"]["recall_global_min"],
                                        "C3": dssum["arms"]["C3"]["recall_global_min"]}
        summary["datasets"][ds] = dssum

        # ---- plots ----
        turns = [t["turnover"] for t in seeds[sid[0]]["arms"]["A1"]["trajectory"]]
        plt.figure(figsize=(7, 5))
        for a in ARMS:
            plt.plot(turns, dssum["arms"][a]["recall_global_mean"], marker="o", label=a)
        plt.axhline(floor, ls="--", c="k", alpha=0.5, label=f"floor {floor}")
        plt.xlabel("turnover"); plt.ylabel("recall@10 (global)")
        plt.title(f"{ds}: recall-stability vs turnover ({len(sid)} seeds)")
        plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
        plt.savefig(os.path.join(args.results, f"drift_recall_{ds}.png"), dpi=130); plt.close()

        plt.figure(figsize=(7, 5))
        for a in ARMS:
            ys = [dssum["tco_vs_update_rate"][a][str(u)]["mean"] for u in urates]
            plt.plot(urates, ys, marker="s", label=a)
        plt.xscale("log"); plt.yscale("log")
        plt.xlabel("update_rate (updates/query)  — query-heavy ← → maintenance-heavy")
        plt.ylabel("TCO (s, log)"); plt.title(f"{ds}: TCO vs update_rate (G6 break-even)")
        plt.legend(); plt.grid(alpha=0.3, which="both"); plt.tight_layout()
        plt.savefig(os.path.join(args.results, f"drift_tco_{ds}.png"), dpi=130); plt.close()

    json.dump(summary, open(os.path.join(args.results, "gate2_summary.json"), "w"),
              indent=2, default=float)

    # ---- print ----
    for ds, d in summary["datasets"].items():
        print(f"\n==== Gate-2 :: {ds} ({len(d['seeds'])} seeds) ====")
        for a in ARMS:
            m = d["arms"][a]
            print(f"  {a}: recall_global min={m['recall_global_min']:.3f} final={m['recall_global_final_mean']:.3f} "
                  f"holds_floor={m['holds_floor']} | regen={m['total_regen_s_mean']:.1f}s "
                  f"pq={m['per_query_ms_mean']:.2f}ms")
        print(f"  C1 N*: rebuild every {d['C1_Nstar']['frac_mean']*100:.0f}% updates "
              f"(~{d['C1_Nstar']['n_rebuilds_mean']:.0f} rebuilds, recall@N={d['C1_Nstar']['recall_at_N_mean']:.3f}, "
              f"infeasible={d['C1_Nstar']['infeasible_any']})")
        fired = ", ".join(f"{a}:{v['fired']}({v['rd_cum_regen_s_mean']:.2f}s)"
                          for a, v in d["Rd_regen_fired"].items())
        print(f"  R_d-regen fired: {{{fired}}}")
        print(f"  A-vs-B by TCO (A1<=A2, A1<=C1) across update_rate:")
        for u in summary["update_rates"]:
            r = d["A1_vs_A2_vs_C1_byTCO"][str(u)]
            print(f"     u={u}: A1={r['A1_tco_mean']:.0f}s A2={r['A2_tco_mean']:.0f}s C1={r['C1_tco_mean']:.0f}s "
                  f"| A1<=A2:{r['A1_le_A2']} A1<=C1:{r['A1_le_C1']}")
    print("\nwrote results/gate2_summary.json + drift_recall_*.png + drift_tco_*.png")


if __name__ == "__main__":
    sys.exit(main())
