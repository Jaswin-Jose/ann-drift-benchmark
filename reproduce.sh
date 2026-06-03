#!/usr/bin/env bash
# =============================================================================
# reproduce.sh — run the whole pipeline and regenerate every file in results/.
#
#   ./reproduce.sh
#
# Stages run in dependency order. Each data-dependent stage is skipped (with a
# message) if its dataset is not present under data/, so the figure stage still
# runs from the committed result JSONs even on a fresh clone with no datasets.
# See README.md for dataset layout and the (separate-env) Quake build.
# =============================================================================
set -uo pipefail
cd "$(dirname "$0")"
mkdir -p results

PY=${PYTHON:-$(command -v python3 || command -v python)}
[ -z "$PY" ] && { echo "No python found; set PYTHON=..."; exit 1; }
SEEDS=${SEEDS:-"0 1 2 3 4"}
FAIL=0

run(){ echo; echo ">>> $*"; "$@" || { echo "!! FAILED: $*"; FAIL=1; }; }
have(){ [ -f "$1" ]; }
SIFT=data/sift-128-euclidean.hdf5
GIST=data/gist-960-euclidean.hdf5
T3=data/t3/msturing-10M-clustered.fbin

banner(){ echo; echo "============================================================"; echo " $*"; echo "============================================================"; }

# ---------------------------------------------------------------------------
banner "Stage 1/5 — Static recall-QPS (Gate 1): aggregate_*.json, pareto_*.png"
# ---------------------------------------------------------------------------
for ds in sift1m gist1m; do
  case $ds in sift1m) f=$SIFT;; gist1m) f=$GIST;; esac
  if have "$f"; then
    run $PY src/repro_gate.py --dataset $ds
    for s in $SEEDS; do run $PY src/full_sweep.py --dataset $ds --seed $s; done
    run $PY src/aggregate.py --dataset $ds
  else echo "[skip] $ds static sweep — $f not found"; fi
done

# ---------------------------------------------------------------------------
banner "Stage 2/5 — Synthetic moderate drift: matched_rerun_*.json, gate2_summary.json, drift_recall_*.png"
# ---------------------------------------------------------------------------
ANY_SYN=0
for ds in sift1m gist1m; do
  case $ds in sift1m) f=$SIFT;; gist1m) f=$GIST;; esac
  if have "$f"; then
    ANY_SYN=1
    for s in $SEEDS; do run $PY src/drift/run_drift.py --dataset $ds --seed $s --precompute-gt; done
    run $PY src/drift/matched_rerun.py --dataset $ds
  else echo "[skip] $ds drift — $f not found"; fi
done
[ $ANY_SYN = 1 ] && run $PY src/drift/gate2_aggregate.py --datasets sift1m,gist1m

# ---------------------------------------------------------------------------
banner "Stage 3/5 — Scale-controlled rotating drift (T3-SW): t3sw_msturing.json, t3sw_robust.json"
# ---------------------------------------------------------------------------
if have "$T3"; then
  run $PY src/drift/run_t3_sw.py     # writes t3sw_msturing.json (+ caches shared GT in results/t3sw_gt/)
  run $PY src/drift/t3sw_robust.py   # writes t3sw_robust.json + t3sw_robustness.png
else echo "[skip] T3-SW — $T3 not found (4 GB MS-Turing-10M; see README)"; fi

# ---------------------------------------------------------------------------
banner "Stage 4/5 — External Quake baseline (OPTIONAL: separate quake-env)"
# ---------------------------------------------------------------------------
if [ "${QUAKE:-0}" = 1 ] && $PY -c "import quake" 2>/dev/null; then
  run $PY src/drift/quake_t3sw.py    # writes quake_t3sw.json (needs results/t3sw_gt/ from Stage 3)
else echo "[skip] Quake — build it in a conda env and re-run with QUAKE=1 (see README 'External baseline')"; fi

# ---------------------------------------------------------------------------
banner "Stage 5/5 — Figures (regenerates the paper's figures from result JSONs)"
# ---------------------------------------------------------------------------
run $PY src/drift/make_paper_figs.py    # fig_regime_map, fig_t3sw_bneeded, fig_t3sw_interleave
run $PY src/drift/make_paper_figs2.py   # fig_t3sw_tco, fig_synth_tco, fig_lever_region

echo
if [ $FAIL = 0 ]; then echo "OK — pipeline finished. Results + figures are in results/."
else echo "Pipeline finished WITH ERRORS (see '!! FAILED' lines above)."; fi
exit $FAIL
