"""v2 driver: run maintenance policies over a sliding-window stream and record the exact
matched-recall cost trajectory.

argv   --dataset {msturing,...} --nlist N --L window --step step --methods a,b,c --seed s --tag t
in     data/t3/msturing-10M-clustered.fbin + queries (or an .npy pair via --base/--queries)
out    results/v2/<dataset>_nl<nlist>_<tag>_seed<seed>.json  (one trajectory per method)
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core
import methods as M


def build(name, base, lo, hi, nlist, seed):
    """Method registry: name -> configured Partition subclass."""
    kw = dict(seed=seed)
    table = {
        "static": lambda: M.Static(base, lo, hi, nlist, **kw),
        "recluster": lambda: M.Recluster(base, lo, hi, nlist, every=1, **kw),
        "recluster4": lambda: M.Recluster(base, lo, hi, nlist, every=4, **kw),
        "refresh": lambda: M.Refresh(base, lo, hi, nlist, **kw),
        "lloyd1": lambda: M.Lloyd(base, lo, hi, nlist, iters=1, **kw),
        "splitmerge": lambda: M.SplitMerge(base, lo, hi, nlist, **kw),
        "dedrift": lambda: M.DeDrift(base, lo, hi, nlist, frac=0.05, **kw),
    }
    for extra in getattr(M, "EXTRA", {}).items():
        table[extra[0]] = (lambda f=extra[1]: f(base, lo, hi, nlist, **kw))
    if ":" in name:                      # e.g. "locallloyd:r=8,delta=0.1" or "recluster:every=20"
        cls = {"locallloyd": M.LocalLloyd, "relocate": M.Relocate, "recluster": M.Recluster, "lloyd": M.Lloyd,
               "dedrift": M.DeDrift, "splitmerge": M.SplitMerge}[name.split(":")[0]]
        for item in name.split(":")[1].split("+"):
            k, v = item.split("=")
            kw[k] = float(v) if "." in v else int(v)
        return cls(base, lo, hi, nlist, **kw)
    return table[name]()


def load(dataset):
    if dataset == "msturing":
        root = os.environ.get("R4_DATA", "data/t3")
        return (core.read_fbin(f"{root}/msturing-10M-clustered.fbin"),
                core.read_fbin(f"{root}/queries_10K.fbin"))
    root = os.environ.get("V2_DATA", "data/v2")
    return (np.load(f"{root}/{dataset}_base.npy", mmap_mode="r"),
            np.load(f"{root}/{dataset}_queries.npy"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="msturing")
    ap.add_argument("--nlist", type=int, default=1024)
    ap.add_argument("--L", type=int, default=5_000_000)
    ap.add_argument("--step", type=int, default=250_000)
    ap.add_argument("--methods", default="static,recluster,refresh,lloyd1,splitmerge,dedrift")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="main")
    ap.add_argument("--max-states", type=int, default=0)
    ap.add_argument("--nq", type=int, default=0)
    ap.add_argument("--dump-states", default="", help="comma list of states whose partition is saved")
    args = ap.parse_args()

    base, queries = load(args.dataset)
    if args.nq:
        queries = queries[:args.nq]
    st = core.Stream(base, queries, args.L, args.step, args.dataset)
    n_states = st.n_states if not args.max_states else min(st.n_states, args.max_states)
    print(f"[v2] {args.dataset} base={base.shape} q={queries.shape} L={args.L} step={args.step} "
          f"states={n_states} nlist={args.nlist} threads={core.THREADS}", flush=True)
    t0 = time.perf_counter()
    gts = [st.gt(i) for i in range(n_states)]
    print(f"[v2] ground truth ready in {time.perf_counter() - t0:.0f}s", flush=True)

    os.makedirs("results/v2", exist_ok=True)
    path = f"results/v2/{args.dataset}_nl{args.nlist}_{args.tag}_seed{args.seed}.json"
    out = json.load(open(path)) if os.path.exists(path) else {}
    out["_config"] = vars(args)
    for name in args.methods.split(","):
        lo, hi = st.live_range(0)
        t0 = time.perf_counter()
        p = build(name, base, lo, hi, args.nlist, args.seed)
        traj = []
        for i in range(n_states):
            if i > 0:
                ins, dele = st.delta(i)
                p.advance(ins, dele)
                p.maintain(i)
            ev = core.evaluate(p, queries, gts[i])
            ev.update(state=i, maint_dc=float(p.maint_dc), moved=int(p.moved),
                      maint_s=float(p.maint_s), insert_dc=float(p.insert_dc))
            traj.append(ev)
            if str(i) in args.dump_states.split(","):
                os.makedirs("results/v2_state", exist_ok=True)
                np.savez(f"results/v2_state/{args.dataset}_nl{args.nlist}_{name}_seed{args.seed}_s{i}.npz",
                         cent=p.cent, assign=p.live_assign(), lo=p.lo, hi=p.hi)
            print(f"  [{name}] s{i:02d} nl={ev['nlist']} b90={ev['b@0.9']} dc90={ev['dc@0.9']:.0f} "
                  f"dc95={ev['dc@0.95']:.0f} dc99={ev['dc@0.99']:.0f} cv={ev['size_cv']:.2f} "
                  f"maint_dc={p.maint_dc:.2e} moved={p.moved}", flush=True)
        out[name] = traj
        with open(path + ".tmp", "w") as f:
            json.dump(out, f, indent=1, default=float)
        os.replace(path + ".tmp", path)
        print(f"  == {name} done in {time.perf_counter() - t0:.0f}s -> {path}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
