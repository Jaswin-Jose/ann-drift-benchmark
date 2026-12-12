"""Compare drift arms at matched recall instead of at a fixed probe budget b.

Comparing arms at a fixed b is confounded: maintenance splits leaves, so nlist grows, so at fixed b
the covered fraction b/nlist shrinks and recall drops for purely mechanical reasons. Instead, every
arm gets a recall-targeted probe budget (as in Quake: pick b per checkpoint to reach the recall
floor), and we compare the per-region cost at matched recall.

Per checkpoint, per arm: sweep b over B_GRID; for each region {R_d, R_q, global} record the
MIN b reaching the floor (b_needed = cost to hold that region at matched recall) and the search
latency there. Aggregate the median over the trace.

How to read the output:
  A1 vs C0 (HNSW leaves): cost to hold R_d at the floor. A1 < C0 => maintenance helps (cheaper);
    about equal => neutral; A1 > C0 => maintenance costs more (fragmentation).
  Trigger comparison (D (same as A2) / Q / N, flat leaves): read D on b_needed[R_d] (keeping R_d
    cheap as data grows) and Q on latency[R_q] at matched recall (a CrackIVF-style query trigger
    should make R_q faster, not more accurate).
"""
import sys, os, json, time, argparse
import numpy as np, yaml
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from groundtruth import get_gt
from dmetrics import per_region_recall
from arms import make_arm
from run_drift import build_workload

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="sift1m")
ap.add_argument("--arms", default="A1,C0,C3,A2,Q,N")
ap.add_argument("--qsub", type=int, default=3000)   # subsample test for the b-sweep (speed)
args = ap.parse_args()
cfg = yaml.safe_load(open("recipes.yaml"))
index_nlist = cfg["drift"]["index_nlist"]; floor = cfg["drift"]["tco_recall_floor"]
B_GRID = [1, 2, 4, 8, 16, 32]; EF = 64
REGIONS = ["global", "R_d", "R_q"]

ds, wl = build_workload(cfg, args.dataset, 48)
GT = get_gt(wl, args.dataset, 10, 48)
rng = np.random.default_rng(0)
nq = ds.queries.shape[0]
sub = np.arange(nq) if args.qsub >= nq else np.sort(rng.choice(nq, args.qsub, replace=False))
Q = np.ascontiguousarray(ds.queries[sub]); qreg = wl.query_region[sub]
print(f"[{args.dataset}] matched-recall re-run: arms={args.arms} qsub={sub.size} floor={floor} B={B_GRID}")

def min_b_per_region(arm, gt_sub):
    """Sweep b; return per-region {b_needed, latency_s, recall_at_b_needed} at the floor."""
    rec = {b: None for b in B_GRID}; lat = {}
    for b in B_GRID:
        arm.set_param((EF, b))
        t0 = time.perf_counter(); ids = arm.search(Q, 10); lat[b] = (time.perf_counter() - t0) / Q.shape[0]
        rec[b] = per_region_recall(ids, gt_sub, qreg, 10)
    res = {}
    for reg in REGIONS:
        hit = [b for b in B_GRID if (rec[b][reg] is not None and rec[b][reg] >= floor)]
        if hit:
            bn = min(hit); res[reg] = {"b_needed": bn, "latency_ms": lat[bn] * 1e3,
                                       "recall": rec[bn][reg]}
        else:
            bmax = B_GRID[-1]; res[reg] = {"b_needed": None, "latency_ms": lat[bmax] * 1e3,
                                           "recall_at_bmax": rec[bmax][reg]}
    return res

out = {}
for arm_name in args.arms.split(","):
    arm = make_arm(arm_name, ds.base, wl.initial_live(), regions=wl.regions,
                   nlist=index_nlist, b=8, ef=EF, threads=48, index_seed=0)
    per_ck = []
    for i, frac in wl.checkpoints():
        ins, dele = wl.delta(i); arm.ingest(ins); arm.remove(dele)
        if arm_name == "Q":                       # drive query-trigger with the R_q-hot stream
            qb, _ = wl.query_batch(i); arm.set_param((EF, 8)); arm.search(np.ascontiguousarray(ds.queries[qb]), 10)
        arm.maybe_maintain()
        gt_sub = GT[i][sub]                        # align GT rows with the subsampled queries
        mb = min_b_per_region(arm, gt_sub)
        per_ck.append({"turnover": frac, "nlist": len(getattr(arm, "leaves", [1])),
                       **{reg: mb[reg] for reg in REGIONS}})
    # aggregate medians over the trace (b_needed where defined; latency)
    def med(reg, key):
        vals = [c[reg][key] for c in per_ck if c[reg].get(key) is not None]
        return float(np.median(vals)) if vals else None
    out[arm_name] = {"b_needed_med": {reg: med(reg, "b_needed") for reg in REGIONS},
                     "latency_ms_med": {reg: med(reg, "latency_ms") for reg in REGIONS},
                     "Rd_floor_misses": sum(1 for c in per_ck if c["R_d"]["b_needed"] is None),
                     "nlist_final": per_ck[-1]["nlist"], "trajectory": per_ck}
    r = out[arm_name]
    print(f"  {arm_name:>3}: b_needed_med R_d={r['b_needed_med']['R_d']} R_q={r['b_needed_med']['R_q']} "
          f"glob={r['b_needed_med']['global']} | lat_ms R_q={r['latency_ms_med']['R_q']} "
          f"| nlist {index_nlist}->{r['nlist_final']} | R_d floor-misses={r['Rd_floor_misses']}/20")

os.makedirs("results", exist_ok=True)
json.dump(out, open(f"results/matched_rerun_{args.dataset}.json", "w"), indent=2, default=float)
print(f"\nwrote results/matched_rerun_{args.dataset}.json")
print("READ: stress A1 vs C0 -> b_needed_med[R_d] (lower=maintenance cheaper to hold R_d at floor)")
print("      G2  D(=A2) -> b_needed_med[R_d];  Q -> latency_ms_med[R_q] at matched recall vs N")
