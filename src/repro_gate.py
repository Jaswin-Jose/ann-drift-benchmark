"""Baseline reproduction check, run before the main sweeps.

Sanity checks on the evaluation code: is the recall metric, the ground-truth alignment and
the distance computation correct? The labels C1-C5 match the keys in the output JSON.
The run passes only if all of C1-C4 hold:
  C1  Flat L2 recall@10 == 1.000 (tie-tolerant >= 0.999)         -> metric+GT+recall correct
  C2  IVFFlat @ nprobe=nlist recall@10 == 1.000 (>= 0.999)        -> IVF routing exact when exhaustive
  C3  HNSW recall@10 monotone in ef, asymptote >= 0.99           -> matches published HNSW SIFT1M
  C4  IVFPQ recall@10 monotone in nprobe, saturates < 1.0        -> matches published PQ behavior
  C5  Pareto ordering: at matched recall@10≈0.9, HNSW QPS > IVFPQ -> HNSW is the bar to clear
      (C5 is read off the logged frontiers; it is not part of the pass/fail verdict.)

Produces the recall@10-vs-QPS frontiers for HNSW and IVF-PQ and logs them to W&B + CSV.
"""
from __future__ import annotations
import sys, os, json, argparse, platform
import numpy as np
import yaml
import faiss

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import load_hdf5
from baselines import FlatL2, HNSW, IVFPQ, IVFFlat, set_faiss_threads
from harness import eval_point
from metrics import peak_rss_mb, faiss_index_bytes
import wb


def monotone_nondecreasing(xs, tol=0.01):
    return all(xs[i + 1] >= xs[i] - tol for i in range(len(xs) - 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipes", default="recipes.yaml")
    ap.add_argument("--dataset", default="sift1m")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.recipes))
    dcfg = cfg["datasets"][args.dataset]
    m = cfg["measure"]
    k = m["k"]; st = m["qps_threads"]; mt = m["qps_threads_multi"]
    reps = m["qps_repeats"]; bt = m["build_threads"]

    print(f"== Reproduction gate :: {args.dataset} ==")
    print(f"faiss {faiss.__version__} | omp_max={faiss.omp_get_max_threads()} | "
          f"node={platform.node()}")
    ds = load_hdf5(dcfg["hdf5"], args.dataset)
    print(f"loaded {ds.name}: base={ds.base.shape} queries={ds.queries.shape} "
          f"gt={ds.gt.shape} metric={ds.metric}")

    wb.wb_init("g1-hybrid", f"repro_gate_{args.dataset}",
               config={"dataset": args.dataset, "stage": "repro_gate", **cfg})
    results = {"hnsw": [], "ivfpq": [], "ivfflat": []}
    checks = {}

    # ---- C1: exact flat (recall is thread-independent; use many threads for speed) ----
    flat = FlatL2().build(ds.base, build_threads=bt)
    row, _ = eval_point(flat, None, ds, k=k, threads=bt, repeats=1, param_name="param")
    checks["C1_flat_recall10"] = row["recall@10"]
    print(f"[C1] flat recall@10 = {row['recall@10']:.6f}  (qps={row['qps']:.1f})")
    wb.wb_log({"check": "C1_flat", **row})
    del flat

    # ---- HNSW frontier (C3) ----
    hp = cfg["hnsw"]
    hnsw = HNSW(M=hp["M"], efConstruction=hp["efConstruction"]).build(ds.base, build_threads=bt)
    hnsw_bytes = faiss_index_bytes(hnsw.index)
    print(f"[HNSW] built M={hp['M']} efC={hp['efConstruction']} "
          f"in {hnsw.build_time_s:.1f}s, {hnsw_bytes/1e6:.0f} MB "
          f"({hnsw_bytes/ds.n_base:.1f} B/vec)")
    for ef in hp["ef_sweep"]:
        row, _ = eval_point(hnsw, ef, ds, k=k, threads=st, repeats=reps,
                            multi_threads=mt, param_name="ef",
                            extra={"M": hp["M"], "efConstruction": hp["efConstruction"],
                                   "index_bytes": hnsw_bytes,
                                   "bytes_per_vec": hnsw_bytes / ds.n_base})
        results["hnsw"].append(row)
        print(f"  ef={ef:4d}  recall@10={row['recall@10']:.4f}  qps={row['qps']:8.1f}  "
              f"qps16={row.get('qps_multi',0):8.1f}")
        wb.wb_log({"method": "hnsw", **row})
    del hnsw

    # ---- IVF-PQ frontier (C4) ----
    ip = cfg["ivfpq"]
    pq_m = ip["gist_m"] if args.dataset == "gist1m" else ip["m"]
    ivfpq = IVFPQ(nlist=ip["nlist"], m=pq_m, nbits=ip["nbits"]).build(
        ds.base, build_threads=bt, train_sample=cfg["hybrid"]["router_sample"])
    ivfpq_bytes = faiss_index_bytes(ivfpq.index)
    print(f"[IVFPQ] built nlist={ip['nlist']} m={pq_m} nbits={ip['nbits']} "
          f"in {ivfpq.build_time_s:.1f}s, {ivfpq_bytes/1e6:.0f} MB "
          f"({ivfpq_bytes/ds.n_base:.1f} B/vec)")
    for nprobe in ip["nprobe_sweep"]:
        row, _ = eval_point(ivfpq, nprobe, ds, k=k, threads=st, repeats=reps,
                            multi_threads=mt, param_name="nprobe",
                            extra={"nlist": ip["nlist"], "pq_m": pq_m, "nbits": ip["nbits"],
                                   "index_bytes": ivfpq_bytes,
                                   "bytes_per_vec": ivfpq_bytes / ds.n_base})
        results["ivfpq"].append(row)
        print(f"  nprobe={nprobe:4d}  recall@10={row['recall@10']:.4f}  qps={row['qps']:8.1f}")
        wb.wb_log({"method": "ivfpq", **row})
    del ivfpq

    # ---- IVFFlat sanity (C2) ----
    ivff = IVFFlat(nlist=ip["nlist"]).build(ds.base, build_threads=bt,
                                            train_sample=cfg["hybrid"]["router_sample"])
    for nprobe in ip["ivfflat_nprobe_sweep"]:
        row, _ = eval_point(ivff, nprobe, ds, k=k, threads=st, repeats=1, param_name="nprobe")
        results["ivfflat"].append(row)
        print(f"  [IVFFlat] nprobe={nprobe:4d} recall@10={row['recall@10']:.4f} qps={row['qps']:8.1f}")
        wb.wb_log({"method": "ivfflat", **row})
    checks["C2_ivfflat_full_recall10"] = results["ivfflat"][-1]["recall@10"]
    del ivff

    # ---- Evaluate checks ----
    hnsw_rec = [r["recall@10"] for r in results["hnsw"]]
    ivfpq_rec = [r["recall@10"] for r in results["ivfpq"]]
    checks["C3_hnsw_monotone"] = monotone_nondecreasing(hnsw_rec)
    checks["C3_hnsw_asymptote"] = max(hnsw_rec)
    checks["C4_ivfpq_monotone"] = monotone_nondecreasing(ivfpq_rec)
    checks["C4_ivfpq_asymptote"] = max(ivfpq_rec)

    ref = cfg["reference"]
    verdict = {
        "C1_flat_exact": checks["C1_flat_recall10"] >= 0.999,
        "C2_ivfflat_exact": checks["C2_ivfflat_full_recall10"] >= 0.999,
        "C3_hnsw_monotone": checks["C3_hnsw_monotone"],
        "C3_hnsw_asymptote_ok": checks["C3_hnsw_asymptote"] >= ref["hnsw_recall10_asymptote_min"],
        "C4_ivfpq_monotone": checks["C4_ivfpq_monotone"],
        "C4_ivfpq_below_1": checks["C4_ivfpq_asymptote"] < 1.0,
    }
    passed = all(verdict.values())

    summary = {"dataset": args.dataset, "checks": checks, "verdict": verdict,
               "GATE_PASSED": passed, "peak_rss_mb": peak_rss_mb()}
    os.makedirs("results", exist_ok=True)
    with open(f"results/repro_gate_{args.dataset}.json", "w") as f:
        json.dump({"summary": summary, "results": results}, f, indent=2, default=float)
    wb.wb_log({"gate_summary": json.dumps(summary, default=float)})
    wb.wb_finish()

    print("\n== GATE VERDICT ==")
    for kk, vv in verdict.items():
        print(f"  {'PASS' if vv else 'FAIL'}  {kk}")
    print(f"  C1 flat recall@10           = {checks['C1_flat_recall10']:.6f}")
    print(f"  C2 IVFFlat@full recall@10   = {checks['C2_ivfflat_full_recall10']:.6f}")
    print(f"  C3 HNSW recall@10 asymptote = {checks['C3_hnsw_asymptote']:.6f}")
    print(f"  C4 IVFPQ recall@10 asymptote= {checks['C4_ivfpq_asymptote']:.6f}")
    print(f"\n  >>> REPRODUCTION GATE: {'PASSED' if passed else 'FAILED'} <<<")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
