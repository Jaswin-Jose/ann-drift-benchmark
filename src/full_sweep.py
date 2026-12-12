"""Full Pareto sweep for one (dataset, seed). Seeds can be run in parallel as separate processes.

Per seed, builds flat HNSW (permuted insertion order), IVF-PQ (seeded training subsample),
and the hybrid at each leaf_size (kmeans seed = seed), then sweeps each method's params and
records every operating point (recall@{1,10}, single- & multi-thread QPS, build time, bytes).
Writes results/sweep_<dataset>_seed<seed>.json. Aggregation + t-tests + plot: aggregate.py.
"""
from __future__ import annotations
import sys, os, json, argparse, platform, time
import numpy as np
import yaml
import faiss

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import load_hdf5, load_sift100k
from baselines import HNSW, IVFPQ, set_faiss_threads
from hybrid import Hybrid
from harness import eval_point
from metrics import faiss_index_bytes, peak_rss_mb
import wb


class Remap:
    """Wrap a method built on permuted base; remap returned ids back to original."""
    def __init__(self, method, perm):
        self.m = method; self.perm = perm
        self.name = method.name; self.build_time_s = method.build_time_s
        self.index = getattr(method, "index", None)
    def set_param(self, p): self.m.set_param(p)
    def search(self, q, k):
        ids = self.m.search(q, k)
        return np.where(ids >= 0, self.perm[np.clip(ids, 0, len(self.perm) - 1)], -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipes", default="recipes.yaml")
    ap.add_argument("--dataset", default="sift1m")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--build-threads", type=int, default=None)
    ap.add_argument("--multi", action="store_true",
                    help="also measure fixed-thread (multi) QPS (noisy under parallel seeds)")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.recipes))
    m = cfg["measure"]; k = m["k"]; st = m["qps_threads"]
    mt = m["qps_threads_multi"] if args.multi else None
    reps = m["qps_repeats"]; bt = args.build_threads or m["build_threads"]
    seed = args.seed

    if args.dataset == "sift100k":
        sift1m = load_hdf5(cfg["datasets"]["sift1m"]["hdf5"], "sift1m")
        s = cfg["datasets"]["sift100k"]
        ds = load_sift100k(sift1m, s["n_base"], s["gt_cache"], k=100, threads=bt); del sift1m
    else:
        ds = load_hdf5(cfg["datasets"][args.dataset]["hdf5"], args.dataset)
    print(f"== sweep {args.dataset} seed={seed} == faiss {faiss.__version__} node={platform.node()} "
          f"base={ds.base.shape} q={ds.queries.shape}")

    wb.wb_init("g1-hybrid", f"sweep_{args.dataset}_seed{seed}",
               config={"stage": "full_sweep", "dataset": args.dataset, "seed": seed, **cfg})
    rng = np.random.default_rng(seed)
    points = []  # all operating points for this seed

    def log_points(method_name, rows):
        for r in rows:
            r["seed"] = seed; points.append(r)
            wb.wb_log({"method": method_name, **{kk: vv for kk, vv in r.items()
                                                 if not isinstance(vv, (list, dict))}})

    # ---- flat HNSW (permuted insertion order) ----
    perm = rng.permutation(ds.n_base)
    base_perm = np.ascontiguousarray(ds.base[perm])
    hp = cfg["hnsw"]
    h = HNSW(M=hp["M"], efConstruction=hp["efConstruction"]).build(base_perm, build_threads=bt)
    hbytes = faiss_index_bytes(h.index)
    hr = Remap(h, perm); hr.build_time_s = h.build_time_s
    rows = []
    for ef in hp["ef_sweep"]:
        row, _ = eval_point(hr, ef, ds, k=k, threads=st, repeats=reps, multi_threads=mt,
                            param_name="ef", extra={"M": hp["M"], "efConstruction": hp["efConstruction"],
                                                     "index_bytes": hbytes, "bytes_per_vec": hbytes/ds.n_base,
                                                     "build_time_s": h.build_time_s})
        rows.append(row); print(f"  HNSW ef={ef:4d} r10={row['recall@10']:.4f} qps={row['qps']:.0f}")
    log_points("hnsw", rows); del h, hr, base_perm

    # ---- IVF-PQ ----
    ip = cfg["ivfpq"]; pq_m = ip["gist_m"] if args.dataset == "gist1m" else ip["m"]
    ivf = IVFPQ(nlist=ip["nlist"], m=pq_m, nbits=ip["nbits"])
    # vary training subsample by seed
    ts = cfg["hybrid"]["router_sample"]
    sel = rng.choice(ds.n_base, size=min(ts, ds.n_base), replace=False)
    ivf.build(np.ascontiguousarray(ds.base), build_threads=bt, train_sample=None) if ts >= ds.n_base \
        else ivf.build(ds.base, build_threads=bt, train_sample=ts)
    ibytes = faiss_index_bytes(ivf.index)
    rows = []
    for nprobe in ip["nprobe_sweep"]:
        row, _ = eval_point(ivf, nprobe, ds, k=k, threads=st, repeats=reps, multi_threads=mt,
                            param_name="nprobe", extra={"nlist": ip["nlist"], "pq_m": pq_m,
                                                         "nbits": ip["nbits"], "index_bytes": ibytes,
                                                         "bytes_per_vec": ibytes/ds.n_base,
                                                         "build_time_s": ivf.build_time_s})
        rows.append(row); print(f"  IVFPQ np={nprobe:4d} r10={row['recall@10']:.4f} qps={row['qps']:.0f}")
    log_points("ivfpq", rows); del ivf

    # ---- hybrid (per leaf_size) ----
    hb = cfg["hybrid"]
    for leaf_size in hb["leaf_size_sweep"]:
        hyb = Hybrid(leaf_size=leaf_size, leaf_M=hb["leaf_M"],
                     leaf_efConstruction=hb["leaf_efConstruction"],
                     kmeans_iter=hb["router_kmeans_iter"], router_sample=hb["router_sample"],
                     seed=seed).build(ds.base, build_threads=bt)
        hybytes = hyb.index_bytes()
        print(f"  [hyb leaf={leaf_size}] {hyb.leaf_stats} build={hyb.build_time_s:.1f}s "
              f"({hybytes/ds.n_base:.0f} B/vec)")
        rows = []
        for b in hb["b_sweep"]:
            if b > hyb.nlist:
                continue
            for ef in hb["ef_sweep"]:
                row, _ = eval_point(hyb, (ef, b), ds, k=k, threads=st, repeats=reps,
                                    multi_threads=mt, param_name="ef",
                                    extra={"ef": ef, "b": b, "leaf_size": leaf_size,
                                           "nlist": hyb.nlist, "index_bytes": hybytes,
                                           "bytes_per_vec": hybytes/ds.n_base,
                                           "build_time_s": hyb.build_time_s,
                                           "build_router_s": hyb.build_router_s,
                                           "build_leaves_s": hyb.build_leaves_s})
                rows.append(row)
                print(f"    HYB leaf={leaf_size} b={b:2d} ef={ef:4d} "
                      f"r10={row['recall@10']:.4f} qps={row['qps']:.0f}")
        log_points("hybrid", rows); del hyb

    out = {"dataset": args.dataset, "seed": seed, "node": platform.node(),
           "peak_rss_mb": peak_rss_mb(), "points": points}
    os.makedirs("results", exist_ok=True)
    fn = f"results/sweep_{args.dataset}_seed{seed}.json"
    with open(fn, "w") as f:
        json.dump(out, f, indent=2, default=float)
    wb.wb_finish()
    print(f"\nwrote {fn} ({len(points)} operating points)  peak_rss={peak_rss_mb():.0f}MB")


if __name__ == "__main__":
    main()
