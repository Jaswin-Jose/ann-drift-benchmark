"""Remaining paper figures, from the saved result JSONs (no experiments are run):
  4. fig_t3sw_tco.png     : TCO vs update_rate on the rotating window (C0 / A1 / full-recluster
                            baseline R), showing where the costs break even
  5. fig_synth_tco.png    : synthetic-drift TCO vs update_rate with 5-seed error bars
                            (C0/A1/C3/A2/C1, from gate2_summary.json)
  6. fig_lever_region.png : per-region effect of maintenance on SIFT1M: R_d b_needed(turnover)
                            for C0 vs A1 vs C3 (R_q shown for reference, flat)
Sources: results/t3sw_msturing.json, results/gate2_summary.json, results/matched_rerun_sift1m.json
"""
import json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = "results"
mst = json.load(open(f"{OUT}/t3sw_msturing.json"))
g2 = json.load(open(f"{OUT}/gate2_summary.json"))
mr = json.load(open(f"{OUT}/matched_rerun_sift1m.json"))

# ---------- Fig 4: TCO break-even (rotating window TCO vs update_rate) ----------
ur = [0.0625, 0.25, 1.0, 4.0, 16.0]
fig, ax = plt.subplots(figsize=(6.0, 4.0))
sty = {"C0": ("#dc2626", "o-", "C0 static"),
       "A1": ("#2563eb", "s-", "A1 incremental re-center"),
       "R":  ("#16a34a", "^--", "R full rebuild @N*")}
for a, (c, m, lab) in sty.items():
    y = [mst[a]["tco_vs_update_rate"][str(u)] for u in ur]
    ax.plot(ur, y, m, color=c, lw=2, label=lab)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("update rate u (updates / query)"); ax.set_ylabel("total cost of ownership (s)")
ax.set_title("Rotating window: TCO break-even (MS-Turing-10M)")
ax.axvspan(0.04, 1.0, color="#dbeafe", alpha=0.5)
ax.text(0.13, ax.get_ylim()[1]*0.4, "query-heavy:\nA1 = R (TCO-equiv.)", fontsize=8, ha="center")
ax.text(8, ax.get_ylim()[0]*3, "update-heavy:\nA1 < R", fontsize=8, ha="center")
ax.legend(fontsize=8.5); ax.grid(alpha=0.3, which="both")
plt.tight_layout(); plt.savefig(f"{OUT}/fig_t3sw_tco.png", dpi=150); plt.close()

# ---------- Fig 5: synthetic TCO vs update_rate with 5-seed error bars ----------
fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0), sharey=False)
labs = {"C0": ("#dc2626", "C0 static"), "A1": ("#2563eb", "A1 drift (HNSW)"),
        "C3": ("#7c3aed", "C3 card. (HNSW)"), "A2": ("#0891b2", "A2 drift (flat)"),
        "C1": ("#6b7280", "C1 monolithic")}
for ax, ds in zip(axes, ["sift1m", "gist1m"]):
    t = g2["datasets"][ds]["tco_vs_update_rate"]
    for a, (c, lab) in labs.items():
        if a not in t: continue
        mean = [t[a][str(u)]["mean"] for u in ur]; std = [t[a][str(u)]["std"] for u in ur]
        ax.errorbar(ur, mean, yerr=std, fmt="o-", color=c, lw=1.6, ms=4, capsize=3, label=lab)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(ds.upper().replace("1M", "1M"))
    ax.set_xlabel("update rate u (updates / query)"); ax.grid(alpha=0.3, which="both")
axes[0].set_ylabel("TCO (s), 5-seed mean ± std")
axes[0].legend(fontsize=8, loc="upper right")
fig.suptitle("Synthetic moderate drift: maintenance TCO-neutral (matched recall); Path A (HNSW) < Path B (flat)", fontsize=10)
plt.tight_layout(); plt.savefig(f"{OUT}/fig_synth_tco.png", dpi=150); plt.close()

# ---------- Fig 6: per-region lever decomposition (SIFT R_d vs R_q) ----------
to = [round(t["turnover"], 2) for t in mr["C0"]["trajectory"]]
fig, ax = plt.subplots(figsize=(6.2, 3.9))
reg_sty = {"C0": ("#dc2626", "C0 static"), "A1": ("#2563eb", "A1 drift split/merge"),
           "C3": ("#7c3aed", "C3 cardinality split")}
for a, (c, lab) in reg_sty.items():
    rd = [t["R_d"]["b_needed"] for t in mr[a]["trajectory"]]
    ax.plot(to, rd, "o-", color=c, lw=2, label=f"{lab}  (R_d, drifted)")
# R_q reference (stable region): flat for all arms, so plot C0's as representative
rq = [t["R_q"]["b_needed"] for t in mr["C0"]["trajectory"]]
ax.plot(to, rq, "k:", lw=1.5, alpha=0.7, label="R_q stable region (all arms)")
ax.set_xlabel("turnover fraction"); ax.set_ylabel("matched-recall b_needed (per region)")
ax.set_title("Lever decomposition (SIFT1M): split/merge fragments the drifted region")
ax.set_yticks([8, 16]); ax.legend(fontsize=8.3, loc="center left")
ax.annotate("A1/C3 sustain b=16\n(fragmentation)", xy=(0.8, 16), xytext=(0.5, 13.0),
            fontsize=8.3, arrowprops=dict(arrowstyle="->"))
ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(f"{OUT}/fig_lever_region.png", dpi=150); plt.close()

print("wrote fig_t3sw_tco.png, fig_synth_tco.png, fig_lever_region.png")
print("T3SW TCO C0/A1/R @u=1:", [round(mst[a]['tco_vs_update_rate']['1.0']) for a in ['C0','A1','R']])
print("SIFT R_d A1:", [t['R_d']['b_needed'] for t in mr['A1']['trajectory']])
