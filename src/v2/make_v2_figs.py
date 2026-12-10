"""v2 figures and summary tables from results/v2/*.json.

argv   (none)   reads results/v2/, writes results/v2/fig_*.pdf|png and results/v2/summary.json
Figures
  fig_cost_traj     matched-recall cost (distance computations/query) over the stream, per dataset
  fig_b_vs_cost     the probe count b vs the true cost for the static index (why b misleads)
  fig_pareto        share of the static->recluster gap recovered vs cumulative maintenance work
"""
from __future__ import annotations
import glob
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "results/v2"
# fixed entity -> (colour, marker, linestyle, label); colours from the validated categorical palette
STYLE = {
    "static":      ("#e34948", "o", "-",  "Static"),
    "recluster":   ("#52514e", "s", "--", "Full recluster / step"),
    "lloyd1":      ("#eda100", "^", "-",  "Global Lloyd pass / step"),
    "refresh":     ("#e87ba4", "v", ":",  "Centroid refresh only"),
    "splitmerge":  ("#6250d6", "D", "-.", "Split/merge (size-triggered)"),
    "dedrift":     ("#eb6834", "P", "-.", "DeDrift-style"),
    "relocate":    ("#1baf7a", "X", "-",  "Relocation only"),
    "locallloyd":  ("#2a78d6", "*", "-",  "RLL (ours)"),
}
ORDER = ["static", "refresh", "splitmerge", "dedrift", "lloyd1", "relocate", "locallloyd", "recluster"]
DS = [("msturing_nl1024_q2k", "MS-Turing 5M, K=1024"),
      ("msturing_nl4096_q2k", "MS-Turing 5M, K=4096"),
      ("sift_clu_nl1024_main", "SIFT 500k (rotating)"),
      ("gist_clu_nl1024_main", "GIST 500k (rotating)"),
      ("sift_rnd_nl1024_main", "SIFT, random order (control)"),
      ("gist_rnd_nl1024_main", "GIST, random order (control)")]

plt.rcParams.update({"font.size": 7, "axes.titlesize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6,
                     "axes.edgecolor": "#52514e", "figure.facecolor": "white", "pdf.fonttype": 42})


def load(key, seed=0):
    """Merge the result files of one dataset/config (runs were split across tags to parallelise)."""
    out = {}
    stem = key.rsplit("_", 1)[0]
    for tag in (key, key + "b", stem + "_dev"):
        p = f"{R}/{tag}_seed{seed}.json"
        if os.path.exists(p):
            for m, v in json.load(open(p)).items():
                out.setdefault(m, v)
    return out or None


def save(fig, name):
    fig.savefig(f"{R}/{name}.pdf", bbox_inches="tight")
    fig.savefig(f"{R}/{name}.png", bbox_inches="tight", dpi=170)
    plt.close(fig)
    print("wrote", name)


def fig_cost_traj(target="0.9"):
    have = [(k, t) for k, t in DS if load(k)]
    fig, axes = plt.subplots(2, 3, figsize=(7.6, 4.7))
    for ax, (key, title) in zip(axes.ravel(), have):
        d = load(key)
        for m in ORDER:
            if m not in d:
                continue
            c, mk, ls, lab = STYLE[m]
            y = np.array([s[f"dc@{target}"] for s in d[m]]) / 1e3
            x = np.arange(len(y)) / (len(y) - 1)
            ax.plot(x, y, color=c, marker=mk, ls=ls, lw=1.3, ms=3, markevery=2, label=lab)
        ax.set_title(title, loc="left")
        ax.set_xlabel("window turnover")
        ax.set_ylabel("dist. comp. / query (thousands)")
    for ax in axes.ravel()[len(have):]:
        ax.axis("off")
    h, l = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.09))
    fig.tight_layout()
    save(fig, f"fig_cost_traj_{target.replace('.', '')}")


def fig_b_vs_cost():
    have = [(k, t) for k, t in DS[:4] if load(k)]
    fig, axes = plt.subplots(1, len(have), figsize=(1.9 * len(have), 2.1), squeeze=False, sharey=True)
    for ax, (key, title) in zip(axes[0], have):
        s = load(key)["static"]
        x = np.arange(len(s)) / (len(s) - 1)
        b = np.array([v["b@0.9"] for v in s], float)
        dc = np.array([v["dc@0.9"] for v in s], float)
        ax.plot(x, b / b[0], color="#52514e", ls="--", marker="s", ms=3, markevery=2, lw=1.6,
                label="probe count $b$")
        ax.plot(x, dc / dc[0], color="#e34948", marker="o", ms=3, markevery=2, lw=1.6,
                label="distance computations")
        ax.axhline(1.0, color="#52514e", lw=0.6)
        ax.set_title(title.replace(" window", "").replace(", clustered order", " (rotating)"), loc="left")
        ax.set_xlabel("window turnover")
    axes[0][0].set_ylabel("static index, relative to start\n(matched recall@10 = 0.9)")
    axes[0][0].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    save(fig, "fig_b_vs_cost")


def summarise(target="0.9"):
    """Per dataset/method: mean cost over the drifting states, gap recovered, maintenance work."""
    out = {}
    for key, title in DS:
        d = load(key)
        if not d or "static" not in d or "recluster" not in d:
            continue
        st = np.mean([s[f"dc@{target}"] for s in d["static"][1:]])
        rc = np.mean([s[f"dc@{target}"] for s in d["recluster"][1:]])
        rows = {}
        for m in d:
            if m.startswith("_"):
                continue
            c = np.mean([s[f"dc@{target}"] for s in d[m][1:]])
            rows[m] = {"mean_dc": float(c), "end_dc": float(d[m][-1][f"dc@{target}"]),
                       "gap_recovered": float((st - c) / (st - rc)) if abs(st - rc) > 1e-9 else None,
                       "vs_static": float(c / st), "maint_dc": float(d[m][-1]["maint_dc"]),
                       "moved": int(d[m][-1]["moved"]), "nlist_end": int(d[m][-1]["nlist"]),
                       "b_start": int(d[m][0][f"b@{target}"]), "b_end": int(d[m][-1][f"b@{target}"])}
        out[key] = {"title": title, "static_over_recluster": float(st / rc), "methods": rows}
    return out


def fig_pareto(summ):
    keys = [k for k, _ in DS[:4] if k in summ]
    fig, axes = plt.subplots(1, len(keys), figsize=(1.9 * len(keys), 2.3), squeeze=False, sharey=True)
    for ax, key in zip(axes[0], keys):
        rows = summ[key]["methods"]
        for m in ORDER:
            if m not in rows or m == "static":
                continue
            c, mk, _, lab = STYLE[m]
            x = max(rows[m]["maint_dc"], 1e6)        # refresh has zero charged work: floor for log axis
            ax.scatter([x], [100 * rows[m]["gap_recovered"]], color=c, marker=mk,
                       s=110 if m == "locallloyd" else 42, label=lab,
                       edgecolor="white", linewidth=0.6, zorder=3)
        # cost/quality frontiers of the two global baselines run every N steps (N = 1,2,4,10)
        fr = load(key.rsplit("_", 1)[0] + "_frontier")
        if fr:
            st = summ[key]["methods"]["static"]["mean_dc"]
            rc = summ[key]["methods"]["recluster"]["mean_dc"]
            for fam, base_m in (("recluster", "recluster"), ("lloyd", "lloyd1")):
                pts = [(rows[base_m]["maint_dc"], 100 * rows[base_m]["gap_recovered"])]
                for name, tr in fr.items():
                    if name.startswith(fam + ":"):
                        c_ = np.mean([v["dc@0.9"] for v in tr[1:]])
                        pts.append((tr[-1]["maint_dc"], 100 * (st - c_) / (st - rc)))
                pts.sort()
                col = STYLE[base_m][0]
                ax.plot([p_[0] for p_ in pts], [p_[1] for p_ in pts], color=col, lw=1.0, ls=":",
                        marker=STYLE[base_m][1], ms=3.5, mfc="white", zorder=2)
        ax.set_xscale("log")
        ax.axhline(100, color="#52514e", lw=0.6)
        ax.axhline(0, color="#52514e", lw=0.6)
        ax.set_title(summ[key]["title"].replace(" window", "").replace(", clustered order", " (rotating)"), loc="left")
        ax.set_ylim(-8, 122)
        ax.set_xlabel("maintenance work (dist. comp.)")
    axes[0][0].set_ylabel("share of static-to-recluster\ncost gap recovered (%)")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.2))
    fig.tight_layout()
    save(fig, "fig_pareto")


if __name__ == "__main__":
    for t in ("0.9", "0.95", "0.99"):
        summ = summarise(t)
        json.dump(summ, open(f"{R}/summary_{t}.json", "w"), indent=1)
        print(f"\n===== target recall {t} =====")
        for key, v in summ.items():
            print(f"\n{v['title']}   (static costs {v['static_over_recluster']:.2f}x recluster)")
            print(f"  {'method':<12} {'mean dc':>10} {'vs static':>9} {'gap rec.':>8} {'maint dc':>10} {'moved':>10} {'b0->bT':>9}")
            for m in ORDER + sorted(set(v["methods"]) - set(ORDER)):
                if m in v["methods"]:
                    r = v["methods"][m]
                    g = "   n/a" if r["gap_recovered"] is None else f"{100 * r['gap_recovered']:7.0f}%"
                    print(f"  {m:<12} {r['mean_dc']:>10.0f} {r['vs_static']:>9.3f} {g:>8} "
                          f"{r['maint_dc']:>10.2e} {r['moved']:>10d} {r['b_start']:>4d}->{r['b_end']:<4d}")
    fig_cost_traj("0.9")
    fig_cost_traj("0.99")
    fig_b_vs_cost()
    fig_pareto(summarise("0.9"))
