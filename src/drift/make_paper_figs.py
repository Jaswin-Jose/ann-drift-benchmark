"""Generate three of the paper's figures from the saved result JSONs (no experiments are run):
  1. fig_regime_map.png        : two-regime schematic (growth/turnover -> static OK; rotation -> degrade)
  2. fig_t3sw_bneeded.png      : per-arm b_needed(checkpoint) on the rotating window (C0 rises 64->112;
                                 A1 and the full-recluster baseline R stay flat)
  3. fig_t3sw_interleave.png   : interleaved matched-load A1-vs-R benchmark (bars + paired difference;
                                 the gap is within 2 sigma)
All numbers are read from results/t3sw_msturing.json (trajectories) and results/t3sw_robust.json
(interleaved benchmark).
"""
import json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

OUT = "results"
mst = json.load(open(f"{OUT}/t3sw_msturing.json"))
rob = json.load(open(f"{OUT}/t3sw_robust.json"))

# ---------- Fig 1: regime-map schematic ----------
fig, ax = plt.subplots(figsize=(9, 3.4)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 4)
def box(x, y, w, h, title, body, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08", fc=fc, ec="black", lw=1.3))
    ax.text(x + w / 2, y + h - 0.42, title, ha="center", va="center", fontsize=11, fontweight="bold")
    ax.text(x + w / 2, y + (h - 0.7) / 2, body, ha="center", va="center", fontsize=8.6, wrap=True)
box(0.2, 0.4, 4.4, 3.2, "Growth / turnover drift",
    "Probe-budget SLACK holds.\nb_needed flat (SIFT b=8, GIST b~32).\nStatic = maintained at matched recall.\n=> Active maintenance UNNECESSARY.", "#dbeafe")
box(5.4, 0.4, 4.4, 3.2, "Rotating / appearance drift",
    "Static DEGRADES: b_needed 64 -> 112+.\nRe-centering needed.\nIncremental matches full rebuild\n(b=64=64) at ~1/6 the regen.\n=> Rebuild AVOIDABLE (H2).", "#dcfce7")
ax.add_patch(FancyArrowPatch((4.65, 2.0), (5.35, 2.0), arrowstyle="-|>", mutation_scale=18, lw=1.6, color="black"))
ax.text(5.0, 2.35, "drift\nmode", ha="center", va="center", fontsize=7.5)
ax.text(5.0, 3.85, "The regime map", ha="center", fontsize=12, fontweight="bold")
plt.tight_layout(); plt.savefig(f"{OUT}/fig_regime_map.png", dpi=150, bbox_inches="tight"); plt.close()

# ---------- Fig 2: per-arm b_needed(checkpoint) on the rotating window ----------
c0 = [t["b_needed"] for t in mst["C0"]["trajectory"]]
a1 = [t["b_needed"] for t in mst["A1"]["trajectory"]]
r  = [t["b_needed"] for t in mst["R"]["trajectory"]]
x = list(range(len(c0)))
fig, ax = plt.subplots(figsize=(6.2, 3.8))
ax.plot(x, c0, "o-", color="#dc2626", lw=2, label="C0 static (no maintenance)")
ax.plot(x, a1, "s-", color="#2563eb", lw=2, label="A1 incremental re-center")
ax.plot(x, r,  "^--", color="#16a34a", lw=2, label="R full rebuild @N*")
ax.axhline(64, ls=":", color="gray", alpha=0.7)
ax.set_xlabel("checkpoint (window rotation progresses ->)"); ax.set_ylabel("matched-recall probe budget  b_needed")
ax.set_title("Rotating window (MS-Turing-10M): static degrades, re-centering holds")
ax.set_xticks(x); ax.legend(fontsize=8.5, loc="upper left"); ax.grid(alpha=0.3)
ax.annotate("static rises to 112+", xy=(9, c0[-1]), xytext=(5.4, 104), fontsize=8.5,
            arrowprops=dict(arrowstyle="->", color="#dc2626"))
ax.annotate("re-centering resets to ~64", xy=(8, r[8]), xytext=(2.2, 86), fontsize=8.5,
            arrowprops=dict(arrowstyle="->", color="#16a34a"))
plt.tight_layout(); plt.savefig(f"{OUT}/fig_t3sw_bneeded.png", dpi=150); plt.close()

# ---------- Fig 3: interleaved matched-load A1-vs-R ----------
il = rob["interleave"]
fig, (axb, axd) = plt.subplots(1, 2, figsize=(8.4, 3.6), gridspec_kw={"width_ratios": [1, 1.05]})
axb.bar(["A1\nincremental", "R\nrebuild"], [il["pq_A1_ms"], il["pq_R_ms"]],
        yerr=[il["pq_A1_std_ms"], il["pq_R_std_ms"]], capsize=6,
        color=["#2563eb", "#16a34a"], alpha=0.85, edgecolor="black")
axb.set_ylabel("per-query latency (ms)  @ b=64, matched load")
axb.set_title(f"Interleaved bench ({il['reps']} reps)")
axb.set_ylim(0, max(il["pq_A1_ms"], il["pq_R_ms"]) * 1.5)
for i, (m, s) in enumerate([(il["pq_A1_ms"], il["pq_A1_std_ms"]), (il["pq_R_ms"], il["pq_R_std_ms"])]):
    axb.text(i, m + s + 0.04, f"{m:.3f}\n±{s:.3f}", ha="center", fontsize=8.5)
# paired diff distribution sketch (mean +- std band)
d, ds = il["paired_diff_ms"], il["paired_diff_std_ms"]
axd.axvspan(d - 2 * ds, d + 2 * ds, color="#fca5a5", alpha=0.35, label="±2σ band")
axd.axvline(0, color="black", lw=1.2, label="no difference")
axd.axvline(d, color="#7c3aed", lw=2.2, label=f"paired Δ(A1−R)={d:+.3f}")
axd.errorbar([d], [0.5], xerr=[ds], fmt="o", color="#7c3aed", capsize=6, ms=8)
axd.set_yticks([]); axd.set_xlabel("paired Δ(A1−R) per-query latency (ms)")
axd.set_title(f"Gap fails 2σ (R faster on {il['frac_R_faster']*100:.0f}% of reps)")
axd.legend(fontsize=8, loc="upper right"); axd.set_ylim(0, 1)
plt.tight_layout(); plt.savefig(f"{OUT}/fig_t3sw_interleave.png", dpi=150); plt.close()

print("wrote results/fig_regime_map.png, fig_t3sw_bneeded.png, fig_t3sw_interleave.png")
print("C0 b_needed:", c0); print("A1 b_needed:", a1); print("R  b_needed:", r)
print("interleave:", {k: round(v, 4) if isinstance(v, float) else v for k, v in il.items()})
