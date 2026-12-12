"""Synthetic-drift turnover/TCO driver for one (dataset, index_seed). sep=far, rho=0 (data drift).

Per checkpoint: apply the stream delta (ingest inserts, tombstone deletes), run the arm's
maintenance policy, then search the full test set and score recall@10 globally and per region
against the shared exact GT; record per-query search time and cumulative + per-region
maintenance cost. C1 is never rebuilt here: its recall-vs-staleness curve (plus the initial
build time, used as the rebuild cost) lets gate2_aggregate.py choose the largest rebuild interval
N* that still holds the recall floor. update_rate is not varied here; gate2_aggregate.py
computes TCO over the update_rate grid analytically.

Modes:
  --precompute-gt   fit+persist regions, build workload, compute+cache all-checkpoint GT, exit.
  --seed S          load persisted regions + cached GT, run all arms, write drift_<ds>_seed<S>.json
"""
from __future__ import annotations
import sys, os, json, argparse, time
import numpy as np, yaml
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import load_hdf5
from regions import fit_regions, save_regions, load_regions
from workload import Workload, WorkloadConfig
from groundtruth import get_gt
from dmetrics import per_region_recall
from arms import make_arm, _faiss_threads

ARMS = ["A1", "A2", "C3", "C0", "C1"]
# (ef, b) search budget per dataset, calibrated at index_nlist so recall starts above the floor
# with headroom in R_d (SIFT R_d~0.974, GIST R_d~0.961). This way recall decay from drift is
# visible and not already cut off at the start.
OPPOINT = {"sift1m": (64, 16), "gist1m": (128, 32)}


def regions_path(name, mass, sep):
    return f"results/regions_cache/{name}_drift_m{mass}_{sep}.npz"


def build_workload(cfg, name, threads):
    mass = cfg["drift"]["region_mass"][name]
    sep = "far"
    ds = load_hdf5(cfg["datasets"][name]["hdf5"], name)
    rp = regions_path(name, mass, sep)
    if os.path.exists(rp):
        rm = load_regions(rp)
    else:
        os.makedirs("results/regions_cache", exist_ok=True)
        # reuse centroids already saved for this dataset (any region config) to skip k-means
        import glob
        cands = glob.glob(f"results/regions_cache/{name}_*.npz")
        cents = load_regions(cands[0]).centroids if cands else None
        rm = fit_regions(ds.base, cfg["drift"]["nlist"], rd_mass=mass, rq_mass=mass,
                         separation=sep, seed=0, kmeans_iter=15, centroids=cents)
        save_regions(rm, rp)
    wcfg = WorkloadConfig(dataset=name, trace="data_drift", nlist=cfg["drift"]["nlist"],
                          rd_mass=mass, rq_mass=mass, separation=sep, rho=0.0,
                          live_frac=cfg["drift"]["live_frac"],
                          n_checkpoints=cfg["drift"]["n_checkpoints"], seed=0)
    return ds, Workload(ds.base, ds.queries, wcfg, regions=rm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipes", default="recipes.yaml")
    ap.add_argument("--dataset", default="sift1m")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--build-threads", type=int, default=32)
    ap.add_argument("--precompute-gt", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.recipes))
    bt = args.build_threads
    ef, b = OPPOINT[args.dataset]
    floor = cfg["drift"]["tco_recall_floor"]

    index_nlist = cfg["drift"].get("index_nlist", cfg["drift"]["nlist"])
    ds, wl = build_workload(cfg, args.dataset, bt)
    print(f"[{args.dataset}] live={wl.live_size} inserts={wl.total_inserts} "
          f"region_nlist={cfg['drift']['nlist']} index_nlist={index_nlist} ef={ef} b={b} "
          f"regions(rd={wl.regions.rd_mass:.3f})")

    if args.precompute_gt:
        t0 = time.perf_counter()
        GT = get_gt(wl, args.dataset, k=10, threads=bt)
        print(f"precomputed GT for {len(GT)} checkpoints in {time.perf_counter()-t0:.1f}s "
              f"(state_key={wl.state_key()})")
        return 0

    GT = get_gt(wl, args.dataset, k=10, threads=bt)     # loads cached (precomputed)
    qreg = wl.query_region
    total_inserts = wl.total_inserts
    report = {"dataset": args.dataset, "seed": args.seed, "ef": ef, "b": b, "floor": floor,
              "total_updates": int(2 * total_inserts), "arms": {}}

    for arm_name in ARMS:
        rebuild_every = None    # C1 accumulate-no-rebuild; partitioned arms ignore this
        arm = make_arm(arm_name, ds.base, wl.initial_live(), regions=wl.regions,
                       nlist=index_nlist, b=b, ef=ef, rebuild_every=rebuild_every,
                       threads=bt, index_seed=args.seed)
        arm.set_param((ef, b))
        rebuild_cost_s = float(arm.maintenance_stats().get("regen_s", 0.0)) if arm_name == "C1" else None
        traj, cum_upd = [], 0
        twall = time.perf_counter()
        for i, frac in wl.checkpoints():
            ins, dele = wl.delta(i)
            cum_upd += int(ins.size + dele.size)
            arm.ingest(ins); arm.remove(dele)
            tm = time.perf_counter(); arm.maybe_maintain(); maint_dt = time.perf_counter() - tm
            arm.set_param((ef, b))
            t0 = time.perf_counter(); ids = arm.search(ds.queries, 10); s_dt = time.perf_counter() - t0
            rr = per_region_recall(ids, GT[i], qreg, 10)
            st = arm.maintenance_stats()
            traj.append({
                "turnover": round(frac, 3), "cum_updates": cum_upd,
                "recall_global": round(rr["global"], 4),
                "recall_R_d": (round(rr["R_d"], 4) if rr["R_d"] is not None else None),
                "recall_R_q": (round(rr["R_q"], 4) if rr["R_q"] is not None else None),
                "recall_rest": (round(rr["rest"], 4) if rr["rest"] is not None else None),
                "search_s": round(s_dt, 4), "per_query_s": s_dt / ds.queries.shape[0],
                "maint_step_s": round(maint_dt, 4),
                "cum_regen_s": round(float(st.get("regen_s", 0.0)), 4),
                "splits": int(st.get("splits", 0)), "merges": int(st.get("merges", 0)),
                "rebuilds": int(st.get("rebuilds", 0)),
                "per_region_regen_s": {k: round(v, 4) for k, v in
                                       st.get("per_region_regen_s", {}).items()},
            })
        report["arms"][arm_name] = {
            "trajectory": traj,
            "rebuild_cost_s": rebuild_cost_s,                  # C1 only (initial build)
            "per_query_s_mean": float(np.mean([t["per_query_s"] for t in traj])),
            "total_regen_s": float(arm.maintenance_stats().get("regen_s", 0.0)),
            "index_mb": round(arm.index_bytes() / 1e6, 1),
            "wall_s": round(time.perf_counter() - twall, 1),
        }
        g = [t["recall_global"] for t in traj]
        print(f"  [{arm_name}] recall_global {g[0]:.3f}->{g[-1]:.3f} (min {min(g):.3f}) "
              f"regen={report['arms'][arm_name]['total_regen_s']:.2f}s "
              f"pq={report['arms'][arm_name]['per_query_s_mean']*1e3:.3f}ms wall={report['arms'][arm_name]['wall_s']}s")

    os.makedirs("results", exist_ok=True)
    fn = f"results/drift_{args.dataset}_seed{args.seed}.json"
    json.dump(report, open(fn, "w"), indent=2, default=float)
    print(f"wrote {fn}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
