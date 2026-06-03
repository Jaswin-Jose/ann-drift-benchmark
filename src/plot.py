"""Plot recall@10 vs QPS Pareto curves from a results JSON with per-method frontiers."""
from __future__ import annotations
import sys, json, argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

STYLE = {
    "hnsw":   ("flat HNSW (Card 1)", "o", "#1f77b4"),
    "ivfpq":  ("IVF-PQ (Card 2)",    "s", "#ff7f0e"),
    "hybrid": ("hybrid (router+leaf-HNSW)", "^", "#2ca02c"),
}


def _front(points, rkey="recall@10", qkey="qps"):
    pts = sorted([(p[rkey], p[qkey]) for p in points if p.get(rkey) is not None],
                 key=lambda x: x[0])
    # keep upper envelope: for ascending recall, max qps seen from the high-recall side
    out, best = [], -1
    for r, q in sorted(pts, key=lambda x: x[0], reverse=True):
        if q > best:
            out.append((r, q)); best = q
    return sorted(out)


def plot_frontiers(frontiers, title, out_png, mean_std=None):
    plt.figure(figsize=(7, 5))
    for method, pts in frontiers.items():
        if not pts:
            continue
        label, marker, color = STYLE.get(method, (method, "x", None))
        f = _front(pts)
        if not f:
            continue
        rs = [p[0] for p in f]; qs = [p[1] for p in f]
        plt.plot(rs, qs, marker=marker, color=color, label=label, linewidth=1.8, markersize=6)
        # faint scatter of all raw points
        allr = [p["recall@10"] for p in pts if p.get("recall@10") is not None]
        allq = [p["qps"] for p in pts if p.get("recall@10") is not None]
        plt.scatter(allr, allq, color=color, alpha=0.15, s=18)
    plt.yscale("log")
    plt.xlabel("recall@10"); plt.ylabel("QPS (single-thread, log)")
    plt.title(title); plt.grid(True, which="both", alpha=0.3); plt.legend()
    plt.tight_layout(); plt.savefig(out_png, dpi=140)
    print(f"wrote {out_png}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("json"); ap.add_argument("--out", default=None)
    ap.add_argument("--title", default=None)
    args = ap.parse_args()
    data = json.load(open(args.json))
    fr = data.get("frontiers") or data.get("results")
    out = args.out or args.json.replace(".json", ".png")
    plot_frontiers(fr, args.title or args.json, out)
