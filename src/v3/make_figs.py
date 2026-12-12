"""v3 figures, LaTeX tables and the numbers quoted in the paper, from results/v3/*.json.

argv   (none)
out    paper/fig_*.pdf, paper/tab_*.tex, results/v3/numbers_print.txt (stdout copy)
"""
from __future__ import annotations
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R, P = "results/v3", "paper"
os.makedirs(P, exist_ok=True)
DS = [("sift_cluh_nl1024", "SIFT"), ("gist_cluh_nl1024", "GIST"), ("msturingh_nl4096", "MS-Turing")]
CTRL = [("sift_rndh_nl1024", "SIFT, random order"), ("gist_rndh_nl1024", "GIST, random order")]
RULES = [("fixed", "Fixed probe count", "#52514e", "s"), ("ratio", "Centroid ratio", "#eda100", "^"),
         ("conann", "ConANN-style", "#6250d6", "D"), ("learned", "Learned", "#2a78d6", "o")]
POL = [("static", "no maintenance"), ("locallloyd", "local maintenance"), ("recluster", "re-clustered every step")]
A0, K0 = "300", "0.01"          # default audits per state and step size
plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 7.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e5e0",
                     "grid.linewidth": 0.6, "axes.edgecolor": "#52514e", "figure.facecolor": "white",
                     "pdf.fonttype": 42, "legend.fontsize": 7})


def load(key):
    p = f"{R}/{key}_seed0.json"
    return json.load(open(p)) if os.path.exists(p) else None


def save(fig, name):
    fig.savefig(f"{P}/{name}.pdf", bbox_inches="tight")
    fig.savefig(f"{R}/{name}.png", bbox_inches="tight", dpi=160)
    plt.close(fig)
    print("wrote", name)


def xs(n, d):
    """Share of the window replaced since state 0."""
    return np.arange(n) * d["_meta"]["step"] / d["_meta"]["L"]


def fig_frozen(al="0.1", reg="stat"):
    have = [(k, t, load(k)) for k, t in DS if load(k)]
    pols = [p for p in POL if all(f"{p[0]}/{reg}" in d for _, _, d in have)]
    one = len(have) == 1                 # a single stream: policies side by side
    nr, nc = (1, len(pols)) if one else (len(pols), len(have))
    fig, axes = plt.subplots(nr, nc, figsize=(2.25 * nc, 1.55 * nr + 0.3),
                             squeeze=False, sharex=True, sharey="row" if one else "col")
    for c, (k, t, d) in enumerate(have):
        for r, (pk, pt) in enumerate(pols):
            ax = axes[0][r] if one else axes[r][c]
            for rk, rl, col, mk in RULES:
                y = d[f"{pk}/{reg}"][al][rk]["frozen"]["recall"]
                ax.plot(xs(len(y), d), y, color=col, marker=mk, ms=2.6, lw=1.2, markevery=2, label=rl)
            ax.axhline(1 - float(al), color="#e34948", lw=0.9, ls="--", label="target")
            ax.set_title(f"{t}: {pt}", loc="left")
            if one or r == len(pols) - 1:
                ax.set_xlabel("share of window replaced")
            if (r == 0) if one else (c == 0):
                ax.set_ylabel("recall@10")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.16 if one else -0.06))
    fig.tight_layout()
    save(fig, f"fig_frozen_{reg}")


def fig_online(al="0.1", reg="stat", rule="learned", pol="static"):
    have = [(k, t, load(k)) for k, t in DS if load(k)]
    one = len(have) == 1                 # a single stream: recall and cost side by side
    fig, axes = plt.subplots(*((1, 2) if one else (2, len(have))),
                             figsize=(5.0, 1.9) if one else (2.25 * len(have), 3.3), squeeze=False, sharex=True)
    if one:
        axes = axes.T
    for c, (k, t, d) in enumerate(have):
        r = d[f"{pol}/{reg}"][al][rule]
        ser = [("frozen", r["frozen"], "#e34948", "-", "Frozen (calibrated once)"),
               ("window", r["window"][A0]["300"], "#1baf7a", "-.", "Sliding-window recalibration"),
               ("online", r["online"][A0][K0], "#2a78d6", "-", "Online level tracking"),
               ("oracle", r["oracle"], "#52514e", ":", "Per-state oracle threshold")]
        for _, s, col, ls, lab in ser:
            x = xs(len(s["recall"]), d)
            axes[0][c].plot(x, s["recall"], color=col, ls=ls, lw=1.4, label=lab)
            if "recall_sd" in s:
                y, e = np.array(s["recall"]), np.array(s["recall_sd"])
                axes[0][c].fill_between(x, y - e, y + e, color=col, alpha=0.15, lw=0)
            axes[1][c].plot(x, np.array(s["cost"]) / 1e3, color=col, ls=ls, lw=1.4)
        axes[0][c].axhline(1 - float(al), color="#52514e", lw=0.6)
        axes[0][c].set_title(t, loc="left")
        axes[1][c].set_xlabel("share of window replaced")
    axes[0][0].set_ylabel("recall@10")
    axes[1][0].set_ylabel("cost ($10^3$ dist. comp.)")
    if one:
        axes[0][0].set_xlabel("share of window replaced")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.05))
    fig.tight_layout()
    if one:
        fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.22))
        fig.legends.pop(0)
    save(fig, f"fig_online_{reg}")


def fig_audits(al="0.1", reg="stat", rule="learned", pol="static"):
    have = [(k, t, load(k)) for k, t in DS if load(k)]
    fig, axes = plt.subplots(1, len(have), figsize=(max(2.25 * len(have), 3.2), 1.9), squeeze=False, sharey=True)
    cols = ["#b9d3f2", "#7fb0e6", "#2a78d6", "#1b4f91", "#0d2a52"]
    for c, (k, t, d) in enumerate(have):
        r = d[f"{pol}/{reg}"][al][rule]
        Al = [str(a) for a in d["_meta"]["A_LIST"]]
        for col, kap in zip(cols, [str(x) for x in d["_meta"]["KAPPAS"]]):
            y = [100 * np.mean(np.abs(np.array(r["online"][A][kap]["recall"][1:]) - (1 - float(al)))) for A in Al]
            axes[0][c].plot([int(a) for a in Al], y, color=col, marker="o", ms=3, lw=1.3, label=f"$\\kappa$={kap}")
        y = 100 * np.mean(np.abs(np.array(r["frozen"]["recall"][1:]) - (1 - float(al))))
        axes[0][c].axhline(y, color="#e34948", ls="--", lw=1.0, label="frozen")
        axes[0][c].set_xscale("log")
        axes[0][c].set_yscale("log")
        axes[0][c].set_title(t, loc="left")
        axes[0][c].set_xlabel("audited queries per step")
    axes[0][0].set_ylabel("mean |recall $-$ target|\nper state (points)")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6 if len(have) > 1 else 3, frameon=False,
               bbox_to_anchor=(0.5, -0.14 if len(have) > 1 else -0.22))
    fig.tight_layout()
    save(fig, "fig_audits")


def m(v):
    return float(np.mean(v[1:]))


def tab_frozen(al="0.1"):
    """Frozen calibration: recall at the first state, mean and minimum over the drifting states."""
    rows = [r"\begin{tabular}{lll" + "rr" * len(RULES) + "}", r"\toprule",
            " & & & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{rl}}}" for _, rl, _, _ in RULES) + r" \\",
            "Stream & Index & Queries" + " & mean & min" * len(RULES) + r" \\", r"\midrule"]
    for k, t in DS + CTRL:
        d = load(k)
        if not d:
            continue
        for pk, pt in POL:
            for reg, rt in (("stat", "stationary"), ("track", "tracking")):
                if f"{pk}/{reg}" not in d:
                    continue
                cells = []
                for rk, _, _, _ in RULES:
                    y = d[f"{pk}/{reg}"][al][rk]["frozen"]["recall"]
                    cells += [f"{m(y):.3f}", f"{min(y):.3f}"]
                rows.append(f"{t} & {pt} & {rt} & " + " & ".join(cells) + r" \\")
        rows.append(r"\addlinespace")
    rows += [r"\bottomrule", r"\end{tabular}"]
    open(f"{P}/tab_frozen_{al.replace('.', '')}.tex", "w").write("\n".join(rows) + "\n")


def tab_online(al="0.1", pol="static"):
    """Online tracking at the default setting: recall mean/min over states, cost relative to the
    per-state oracle of the same rule, and to the retrained learned rule."""
    rows = [r"\begin{tabular}{lll rrr rrr r}", r"\toprule",
            r" & & & \multicolumn{3}{c}{Frozen} & \multicolumn{3}{c}{Online} & Oracle \\",
            r"Stream & Queries & Rule & mean & min & cost & mean & min & cost & cost \\", r"\midrule"]
    for k, t in DS:
        d = load(k)
        if not d:
            continue
        for reg, rt in (("stat", "stationary"), ("track", "tracking")):
            for rk, rl, _, _ in RULES:
                r = d[f"{pol}/{reg}"][al][rk]
                f, o, orc = r["frozen"], r["online"][A0][K0], r["oracle"]
                rows.append(f"{t} & {rt} & {rl} & {m(f['recall']):.3f} & {min(f['recall'][1:]):.3f} & {m(f['cost']) / 1e3:.1f} & "
                            f"{m(o['recall']):.3f} & {min(o['recall'][1:]):.3f} & {m(o['cost']) / 1e3:.1f} & {m(orc['cost']) / 1e3:.1f}" + r" \\")
            rows.append(r"\addlinespace")
    rows += [r"\bottomrule", r"\end{tabular}"]
    open(f"{P}/tab_online_{pol}_{al.replace('.', '')}.tex", "w").write("\n".join(rows) + "\n")


def tab_proxy(al="0.1", pol="static", reg="stat"):
    """Proxy audits: share scanned and recall of the audit search, realised recall (range over rules)."""
    rows = [r"\begin{tabular}{llrrr}", r"\toprule",
            r"Stream & Audit depth & Scanned & Audit recall & Realised recall \\", r"\midrule"]
    for k, t in DS:
        d = load(k)
        if not d:
            continue
        st, R = d[f"{pol}/{reg}"]["_state"], d[f"{pol}/{reg}"][al]
        for j, lab in enumerate(["$K/16$", "$K/8$", "$K/4$"]):
            sc = [c[j] / n for c, n in zip(st["audit_cost"], st["n_live"])]
            ar = [a[j] for a in st["audit_recall"]]
            rr = [m(R[rk]["proxy"][str(j)][K0]["recall"]) for rk in R]
            rows.append(f"{t} & {lab} & {100 * min(sc):.0f}--{100 * max(sc):.0f}\\% & {min(ar):.3f}--{max(ar):.3f} & "
                        f"{min(rr):.3f}--{max(rr):.3f} \\\\")
        rr = [m(R[rk]["online"][A0][K0]["recall"]) for rk in R]
        rows += [f"{t} & exact & 100\\% & 1.000 & {min(rr):.3f}--{max(rr):.3f} \\\\", r"\addlinespace"]
    rows += [r"\bottomrule", r"\end{tabular}"]
    open(f"{P}/tab_proxy.tex", "w").write("\n".join(rows) + "\n")


def numbers():
    for k, t in DS + CTRL:
        d = load(k)
        if not d:
            continue
        print(f"\n################ {t} ({k}) states={d['_meta']['n_states_used']}")
        for key in [x for x in d if "/" in x]:
            st = d[key]["_state"]
            print(f"\n== {key}  size_cv {st['size_cv'][0]:.2f}->{st['size_cv'][-1]:.2f}  audit_g={st['audit_g']} "
                  f"audit cost/N end={[round(c / st['n_live'][-1], 3) for c in st['audit_cost'][-1]]} "
                  f"audit recall end={[round(c, 4) for c in st['audit_recall'][-1]]} censored={sum(st['rk_censored'])}")
            for al in [a for a in d[key] if not a.startswith("_")]:
                ro = d[key]["_retrained_oracle"][al]
                print(f" alpha={al}   retrained-learned oracle cost mean={m(ro['cost']):.0f}")
                for rk, r in d[key][al].items():
                    f, orc = r["frozen"], r["oracle"]
                    extra = f" lam={r['lam']} kreg={r['kreg']}" if rk == "conann" else ""
                    print(f"  {rk:<8} split-check risk={r['split_check']['mean_test_risk']:.4f} | s0: rec={f['recall'][0]:.4f} "
                          f"cost={f['cost'][0]:.0f} probes={f['probes'][0]:.1f} | frozen mean={m(f['recall']):.4f} "
                          f"min={min(f['recall']):.4f} end={f['recall'][-1]:.4f} cost={m(f['cost']):.0f} | "
                          f"oracle cost={m(orc['cost']):.0f} end={orc['cost'][-1]:.0f}{extra}")
                    for A in r["online"]:
                        s = " ".join(f"k{kk}:{m(o['recall']):.4f}/{min(o['recall'][1:]):.4f}/{m(o['cost']):.0f}/"
                                     f"{100 * np.mean(np.abs(np.array(o['recall'][1:]) - 1 + float(al))):.2f}"
                                     for kk, o in r["online"][A].items())
                        print(f"      online A={A:<5} (mean/min/cost/MAD) {s}")
                    for A in r["window"]:
                        s = " ".join(f"m{mm}:{m(o['recall']):.4f}/{min(o['recall'][1:]):.4f}/{m(o['cost']):.0f}/"
                                     f"{100 * np.mean(np.abs(np.array(o['recall'][1:]) - 1 + float(al))):.2f}"
                                     for mm, o in r["window"][A].items())
                        print(f"      window A={A:<5} {s}")
                    s = " ".join(f"depth{pj}:{m(o[K0]['recall']):.4f}/{min(o[K0]['recall'][1:]):.4f}/{m(o[K0]['cost']):.0f}"
                                 for pj, o in r["proxy"].items())
                    print(f"      proxy A=300 k={K0} {s}")


def seeds(al="0.1"):
    """Spread over clustering seeds (where more than one was run): frozen minimum and online recall."""
    import glob
    for k, t in DS:
        fs = sorted(glob.glob(f"{R}/{k}_seed*.json"))
        if len(fs) < 2:
            continue
        ds = [json.load(open(f)) for f in fs]
        print(f"\n################ seeds: {t} n={len(ds)}")
        for key in ("static/stat", "static/track", "recluster/stat", "recluster/track"):
            if not all(key in d and al in d[key] for d in ds):
                continue
            for rk, _, _, _ in RULES:
                fm = [min(d[key][al][rk]["frozen"]["recall"]) for d in ds]
                om = [m(d[key][al][rk]["online"][A0][K0]["recall"]) for d in ds]
                on = [min(d[key][al][rk]["online"][A0][K0]["recall"][1:]) for d in ds]
                co = [m(d[key][al][rk]["online"][A0][K0]["cost"]) / m(d[key][al][rk]["oracle"]["cost"]) for d in ds]
                print(f"  {key:<15} {rk:<8} frozen min {min(fm):.3f}-{max(fm):.3f} | online mean {min(om):.4f}-{max(om):.4f} "
                      f"min {min(on):.4f} | cost/oracle {min(co):.3f}-{max(co):.3f}")
            st = [m(d[key][al]["learned"]["online"][A0][K0]["cost"]) / m(d[key]["_retrained_oracle"][al]["cost"]) for d in ds]
            print(f"  {key:<15} stale/retrained {min(st):.3f}-{max(st):.3f}")


HDS = [("hnsw_sift_cluh_M16", "SIFT"), ("hnsw_gist_cluh_M16", "GIST")]
HCTRL = [("hnsw_sift_rndh_M16", "SIFT, random order"), ("hnsw_gist_rndh_M16", "GIST, random order")]
HPOL = [("lazy", "tombstones"), ("rebuild", "rebuilt every step")]


def fig_hnsw(al="0.1", reg="stat"):
    """HNSW, fixed efSearch: frozen calibration under both update policies, online tracking on the lazy graph."""
    have = [(k, t, load(k)) for k, t in HDS if load(k)]
    if not have:
        return
    fig, axes = plt.subplots(2, len(have), figsize=(2.6 * len(have), 3.3), squeeze=False, sharex=True)
    for c, (k, t, d) in enumerate(have):
        lz, rb = d[f"lazy/{reg}"][al]["fixed"], d[f"rebuild/{reg}"][al]["fixed"]
        ser = [(rb["frozen"], "#52514e", "--", "Frozen, graph rebuilt every step"),
               (lz["frozen"], "#e34948", "-", "Frozen, tombstones"),
               (lz["online_mult"][A0][K0], "#2a78d6", "-", "Online (multiplicative), tombstones"),
               (lz["oracle"], "#52514e", ":", "Per-state oracle, tombstones")]
        for s_, col, ls, lab in ser:
            x = xs(len(s_["recall"]), d)
            axes[0][c].plot(x, s_["recall"], color=col, ls=ls, lw=1.4, label=lab)
            if "recall_sd" in s_:
                y, e = np.array(s_["recall"]), np.array(s_["recall_sd"])
                axes[0][c].fill_between(x, y - e, y + e, color=col, alpha=0.15, lw=0)
            axes[1][c].plot(x, np.array(s_["cost"]) / 1e3, color=col, ls=ls, lw=1.4)
        axes[0][c].axhline(1 - float(al), color="#52514e", lw=0.6)
        axes[0][c].set_title(f"{t} (HNSW)", loc="left")
        axes[1][c].set_xlabel("share of window replaced")
    axes[0][0].set_ylabel("recall@10")
    axes[1][0].set_ylabel("cost ($10^3$ dist. comp.)")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    save(fig, f"fig_hnsw_{reg}")


def tab_hnsw():
    """HNSW, fixed efSearch: frozen and online recall and cost for every stream, policy, regime and target."""
    rows = [r"\begin{tabular}{lllr rrrr rrr r}", r"\toprule",
            r" & & & & \multicolumn{4}{c}{Frozen} & \multicolumn{3}{c}{Online} & Oracle \\",
            r"Stream & Updates & Queries & Target & state 0 & mean & min & cost & mean & min & cost & cost \\", r"\midrule"]
    for k, t in HDS + HCTRL:
        d = load(k)
        if not d:
            continue
        for pk, pt in HPOL:
            for reg, rt in (("stat", "stationary"), ("track", "tracking")):
                if f"{pk}/{reg}" not in d:
                    continue
                for al in ("0.1", "0.05"):
                    r = d[f"{pk}/{reg}"][al]["fixed"]
                    f, o, orc = r["frozen"], r["online_mult"][A0][K0], r["oracle"]
                    rows.append(f"{t} & {pt} & {rt} & {1 - float(al):.2f} & {f['recall'][0]:.3f} & {m(f['recall']):.3f} & "
                                f"{min(f['recall'][1:]):.3f} & {m(f['cost']) / 1e3:.2f} & {m(o['recall']):.3f} & "
                                f"{min(o['recall'][1:]):.3f} & {m(o['cost']) / 1e3:.2f} & {m(orc['cost']) / 1e3:.2f} \\\\")
        rows.append(r"\addlinespace")
    rows += [r"\bottomrule", r"\end{tabular}"]
    open(f"{P}/tab_hnsw.tex", "w").write("\n".join(rows) + "\n")


def numbers_hnsw():
    for k, t in HDS + HCTRL:
        d = load(k)
        if not d:
            continue
        print(f"\n################ HNSW {t} ({k}) states={d['_meta']['n_states_used']} M={d['_meta']['M']} efc={d['_meta']['efc']}")
        for key in [x for x in d if "/" in x]:
            st = d[key]["_state"]
            print(f"== {key} nodes {st['n_nodes'][0]}->{st['n_nodes'][-1]} nonmonotone max={max(st['nonmonotone_queries']):.4f} "
                  f"audit ef={d['_meta']['AUDIT_EF']} audit recall s0={[round(x, 4) for x in st['audit_recall'][0]]} "
                  f"end={[round(x, 4) for x in st['audit_recall'][-1]]} audit cost end={[round(x) for x in st['audit_cost'][-1]]}")
            for al in [a for a in d[key] if not a.startswith("_")]:
                r = d[key][al]["fixed"]
                f, orc = r["frozen"], r["oracle"]
                print(f" alpha={al} split={r['split_check']['mean_test_risk']:.4f} ef0={f['probes'][0]:.0f} | frozen s0={f['recall'][0]:.4f} "
                      f"mean={m(f['recall']):.4f} min={min(f['recall']):.4f} end={f['recall'][-1]:.4f} cost s0={f['cost'][0]:.0f} "
                      f"end={f['cost'][-1]:.0f} | oracle ef {orc['probes'][0]:.0f}->{orc['probes'][-1]:.0f} max {max(orc['probes']):.0f} "
                      f"cost {orc['cost'][0]:.0f}->{orc['cost'][-1]:.0f} mean {m(orc['cost']):.0f}")
                for A in r["online"]:
                    s_ = " ".join(f"k{kk}:{m(o['recall']):.4f}/{min(o['recall'][1:]):.4f}/{m(o['cost']):.0f}/"
                                  f"{100 * np.mean(np.abs(np.array(o['recall'][1:]) - 1 + float(al))):.2f}"
                                  for kk, o in r["online"][A].items())
                    print(f"      online A={A:<5} (mean/min/cost/MAD) {s_}")
                print("      proxy A=300 " + " ".join(f"ef{e}:{m(o[K0]['recall']):.4f}" for e, o in zip(d['_meta']['AUDIT_EF'], r["proxy"].values())))


if __name__ == "__main__":
    numbers()
    seeds()
    numbers_hnsw()
    for reg in ("stat", "track"):
        fig_hnsw(reg=reg)
    tab_hnsw()
    for reg in ("stat", "track"):
        fig_frozen(reg=reg)
        fig_online(reg=reg)
    fig_audits()
    for al in ("0.1", "0.05"):
        tab_frozen(al)
        tab_online(al)
    tab_proxy()
