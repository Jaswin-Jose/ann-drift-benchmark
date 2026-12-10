"""v2: emit the paper's main table (paper_v2/table_main.tex) and print the key numbers quoted in
the text, straight from results/v2/*.json so every figure in the paper traces to a result file.

argv   (none)
"""
from __future__ import annotations
import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_v2_figs import load, summarise, R

COLS = [("msturing_nl1024_q2k", "MS-Turing, $K{=}1024$"), ("msturing_nl4096_q2k", "MS-Turing, $K{=}4096$"),
        ("sift_clu_nl1024_main", "SIFT, $K{=}1024$"), ("gist_clu_nl1024_main", "GIST, $K{=}1024$")]
ROWS = [("static", "Static"), ("refresh", "Refresh"),
        ("splitmerge", "Split/merge"), ("dedrift", "DeDrift-style"),
        ("relocate", "Relocation only"), ("locallloyd", r"\rll\ (ours)"),
        ("lloyd1", "Global Lloyd / step"), ("recluster", "Full recluster / step")]


def main():
    summ = summarise("0.9")
    cols = [(k, t) for k, t in COLS if k in summ]
    lines = [r"\begin{table}[t]", r"\centering\footnotesize",
             r"\caption{Rotating streams, recall@10 = 0.9. \emph{Cost}: distance computations per "
             r"query (thousands), mean over the 20 drifting states. \emph{Gap}: share of the "
             r"static-to-recluster cost gap recovered. \emph{Work}: cumulative maintenance distance "
             r"computations as a percentage of the per-step full recluster.}",
             r"\label{tab:main}", r"\setlength{\tabcolsep}{2.6pt}",
             r"\begin{tabular}{l" + "rrr" * len(cols) + "}", r"\toprule",
             " & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{t}}}" for _, t in cols) + r" \\",
             "Policy" + " & Cost & Gap & Work" * len(cols) + r" \\", r"\midrule"]
    for m, lab in ROWS:
        cells = []
        for k, _ in cols:
            r = summ[k]["methods"].get(m)
            if r is None:
                cells += ["--", "--", "--"]
                continue
            rc = summ[k]["methods"]["recluster"]["maint_dc"]
            w = 100.0 * r["maint_dc"] / rc
            ws = "0" if w == 0 else (f"{w:.2f}" if w < 1 else f"{w:.1f}" if w < 10 else f"{w:.0f}")
            cells += [f"{r['mean_dc'] / 1e3:.1f}", f"{100 * r['gap_recovered']:.0f}\\%", ws + r"\%"]
        lines.append(lab + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    os.makedirs("paper_v2", exist_ok=True)
    open("paper_v2/table_main.tex", "w").write("\n".join(lines) + "\n")
    print("wrote paper_v2/table_main.tex")

    print("\n-- static: probe count vs cost, start -> end (recall 0.9) and size CV --")
    for k, t in COLS:
        d = load(k)
        if not d:
            continue
        s = d["static"]
        print(f"  {t:<24} b {s[0]['b@0.9']}->{s[-1]['b@0.9']} ({100 * (s[-1]['b@0.9'] / s[0]['b@0.9'] - 1):+.0f}%) "
              f"max-over-stream {100 * (max(v['b@0.9'] for v in s) / s[0]['b@0.9'] - 1):+.0f}% | "
              f"dc {s[0]['dc@0.9']:.0f}->{s[-1]['dc@0.9']:.0f} ({100 * (s[-1]['dc@0.9'] / s[0]['dc@0.9'] - 1):+.0f}%) "
              f"max {100 * (max(v['dc@0.9'] for v in s) / s[0]['dc@0.9'] - 1):+.0f}% | "
              f"cv {s[0]['size_cv']:.2f}->{s[-1]['size_cv']:.2f} | static/recluster mean {summ[k]['static_over_recluster']:.2f}")
    for t in ("0.95", "0.99"):
        sm = summarise(t)
        print(f"\n-- RLL at recall {t}: gap recovered / static-over-recluster --")
        for k, tt in COLS:
            if k in sm and "locallloyd" in sm[k]["methods"]:
                r = sm[k]["methods"]
                print(f"  {tt:<24} RLL {100 * r['locallloyd']['gap_recovered']:.0f}%  lloyd "
                      f"{100 * r['lloyd1']['gap_recovered']:.0f}%  relocate {100 * r['relocate']['gap_recovered']:.0f}%  "
                      f"static/recl {sm[k]['static_over_recluster']:.2f}")

    print("\n-- seeds (mean +- std over available seeds of gap recovered at 0.9, mean over stream) --")
    for key in ("sift_clu_nl1024_main", "gist_clu_nl1024_main"):
        per = {}
        for seed in (0, 1, 2):
            d = load(key, seed)
            if not d or "recluster" not in d:
                continue
            st = np.mean([v["dc@0.9"] for v in d["static"][1:]])
            rc = np.mean([v["dc@0.9"] for v in d["recluster"][1:]])
            for m in ("lloyd1", "relocate", "locallloyd", "splitmerge", "dedrift"):
                if m in d:
                    c = np.mean([v["dc@0.9"] for v in d[m][1:]])
                    per.setdefault(m, []).append(100 * (st - c) / (st - rc))
            per.setdefault("static/recluster", []).append(st / rc)
        print(" ", key, {m: (len(v), round(float(np.mean(v)), 2), round(float(np.std(v)), 2)) for m, v in per.items()})
    for tag in ("sens", "frontier", "churn", "step5k", "step100k"):
        for ds in ("sift_clu_nl1024", "gist_clu_nl1024", "msturing_nl1024"):
            d = load(f"{ds}_{tag}")
            base = load(f"{ds}_main") or load(f"{ds}_q2k")
            if tag.startswith("step"):
                base = d
            if not d or not base or "static" not in base or "recluster" not in base:
                continue
            st = np.mean([v["dc@0.9"] for v in base["static"][1:]])
            rc = np.mean([v["dc@0.9"] for v in base["recluster"][1:]])
            print(f"\n-- {ds} {tag}: gap recovered (mean over stream) / maint_dc / moved --")
            for m, tr in d.items():
                if m.startswith("_") or (not tag.startswith("step") and ":" not in m):
                    continue
                c = np.mean([v["dc@0.9"] for v in tr[1:]])
                print(f"   {m:<34} {100 * (st - c) / (st - rc):6.1f}%  {tr[-1]['maint_dc']:.2e}  {tr[-1]['moved']}")
    for nl in (256, 4096):
        d = load(f"sift_clu_nl{nl}_main")
        if d and "recluster" in d:
            st = np.mean([v["dc@0.9"] for v in d["static"][1:]])
            rc = np.mean([v["dc@0.9"] for v in d["recluster"][1:]])
            print(f"\n-- sift_clu nlist {nl}: static/recluster {st / rc:.2f}")
            for m, tr in d.items():
                if not m.startswith("_"):
                    c = np.mean([v["dc@0.9"] for v in tr[1:]])
                    print(f"   {m:<12} {100 * (st - c) / (st - rc):6.1f}%  {tr[-1]['maint_dc']:.2e}")


if __name__ == "__main__":
    main()
