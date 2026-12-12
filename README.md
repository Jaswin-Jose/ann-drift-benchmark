# ann-drift-benchmark

Experiments on approximate nearest-neighbour (ANN) indexes whose data change over time. The
repository holds three related studies. Each has its own code folder and result folder, and they
share the datasets.

| Folder | Question |
|--------|----------|
| `src/v3`, `results/v3` | A stopping rule calibrated to a recall target: does the calibration still hold after the indexed data drift, and can it be kept on target from a small sample of audited queries? |
| `src/v2`, `results/v2` | Exact cost of keeping an IVF index at a recall target as the data drift, for several maintenance policies, including a local one (`LocalLloyd`). |
| `src/`, `src/drift`, `results/` | The first study: when does a partitioned index need to be re-partitioned, compared at equal recall, with Quake as an outside reference. |

Datasets are not in the repository (see [Datasets](#datasets)). Every number in the papers comes
from a JSON file under `results/`; the large per-state arrays (`.npz`) are not committed and are
rebuilt by the scripts.

## Requirements

Python 3.10 or later with `numpy`, `faiss-cpu`, `scikit-learn`, `scipy`, `matplotlib`, `h5py` and
`pyyaml`. The HNSW distance counts in `src/v3` were taken with faiss 1.8.

`hpc/run.sh THREADS script.py ...` runs a script with every thread pool (OpenMP, BLAS, faiss) fixed
to `THREADS`. The scripts in `hpc/` are the launch files we used on a shared machine; they write logs
to `logs/` and a `.done` or `.failed` flag when they finish.

## Datasets

| Dataset | Where to put it | Source |
|---------|-----------------|--------|
| SIFT1M (128-d) | `data/sift-128-euclidean.hdf5` | ANN-Benchmarks |
| GIST1M (960-d) | `data/gist-960-euclidean.hdf5` | ANN-Benchmarks |
| MS-Turing-10M | `data/t3/msturing-10M-clustered.fbin`, `data/t3/queries_10K.fbin`, `data/t3/slidingwindow_runbook.yaml` | Big-ANN benchmarks, streaming track |

`src/v2/make_streams.py` turns SIFT and GIST into ordered streams (cluster by cluster, and a random
order as a control) under `data_v2/`. Set `V2_DATA` to use another folder.

## Calibration under drift (`src/v3`)

Code for *Recall calibration goes stale: stopping rules for vector search under index drift, and
recalibration from audited queries*.

| File | What it does |
|------|--------------|
| `make_holdout.py` | Takes a random share of the stream out as queries and records when each one was "current". This gives two query sets: stationary and tracking. |
| `profiles.py` | Stage 1. For every state of the sliding window and every query, records the exact neighbours and how many of them an IVF search finds after each number of probed cells. Policies: no maintenance (`static`), local maintenance (`locallloyd`), full re-clustering (`recluster`). |
| `calib.py` | Stage 2. Four stopping rules (fixed probe count, centroid ratio, ConANN-style, learned), conformal calibration at the first state, the per-state oracle, online recalibration from audited queries (additive and multiplicative updates), a sliding-window baseline and audits by a deeper approximate search. |
| `hnsw_study.py` | The same questions for an HNSW graph with a fixed `efSearch`, with deleted points either filtered out (lazy) or the graph rebuilt at each step. |
| `make_figs.py` | Figures and LaTeX tables in `paper/`, and `results/v3/numbers_print.txt`, which lists every number quoted in the paper. |

To rerun (after building the streams):

```bash
hpc/run.sh 12 src/v3/make_holdout.py --dataset sift_clu --frac 0.03    # also sift_rnd, gist_clu, gist_rnd; msturing with --frac 0.003
hpc/run.sh 12 src/v3/profiles.py --dataset sift_cluh                    # random-order stream: --dataset sift_rndh --policies static
hpc/run.sh 12 src/v3/calib.py --dataset sift_cluh --nlist 1024          # msturingh: --nlist 4096
hpc/run.sh 12 src/v3/hnsw_study.py --dataset sift_cluh                  # random-order stream: --policies lazy
python src/v3/make_figs.py
```

`hpc/v3_stage1.sh`, `v3_stage2.sh`, `v3_seeds.sh` and `v3_hnsw.sh` run these steps for each dataset.

## Maintenance policies at equal recall (`src/v2`)

| File | What it does |
|------|--------------|
| `core.py` | Sliding-window stream, cached exact ground truth, the partition, and `evaluate()`, which gives the exact recall for every probe count and the cost (in distance computations) at a target recall. |
| `methods.py` | Policies: `Static`, `Recluster`, `Lloyd`, `Refresh`, `SplitMerge`, `DeDrift` (our re-implementations of published methods), `Relocate` and `LocalLloyd`. |
| `run_stream.py` | Runs a set of policies on one stream, e.g. `--methods static,recluster,locallloyd:r=64+hi=1.5`. |
| `make_streams.py` | Builds the cluster-ordered and random-ordered streams from SIFT1M and GIST1M. |
| `hnsw_stream.py` | An HNSW graph on the same stream, with deleted points filtered out or the graph rebuilt. |
| `walltime.py` | Rebuilds saved partitions as faiss `IndexIVFFlat` and times them. |
| `make_v2_figs.py`, `gen_tex.py` | Figures, summary tables and the main table. |

```bash
V2_DATA=data_v2 python src/v2/make_streams.py --dataset sift      # and gist
hpc/run.sh 12 src/v2/run_stream.py --dataset sift_clu --nlist 1024 --L 500000 --step 25000 \
    --tag main --methods static,recluster,refresh,lloyd1,splitmerge,dedrift,relocate,locallloyd
hpc/run.sh 12 src/v2/run_stream.py --nlist 1024 --nq 2000 --tag q2k --methods static,recluster,locallloyd
python src/v2/make_v2_figs.py && python src/v2/gen_tex.py
```

Limits: flat cells and one probe count for all queries; one kind of drift (sliding windows that
move cluster by cluster); `SplitMerge` and `DeDrift` are our versions, not the authors' code;
MS-Turing uses the first 2,000 public queries.

## Re-partitioning under drift (`src/`, `src/drift`)

```bash
./reproduce.sh
```

runs the whole first study in order and rewrites the files in `results/`. A step whose dataset is
missing is skipped with a message, so on a fresh clone the script still redraws the figures from
the committed JSON files. Options: `PYTHON=python3.11 SEEDS="0 1 2" QUAKE=1 ./reproduce.sh`.

| Step | Scripts | Output |
|------|---------|--------|
| 1. Static recall vs QPS | `repro_gate.py`, `full_sweep.py` (5 seeds), `aggregate.py` | `aggregate_{sift1m,gist1m}.json`, `pareto_*.png` |
| 2. Synthetic moderate drift | `drift/run_drift.py` (5 seeds), `drift/matched_rerun.py`, `drift/gate2_aggregate.py` | `matched_rerun_*.json`, `gate2_summary.json`, `drift_recall_*.png` |
| 3. Sliding-window drift on MS-Turing | `drift/run_t3_sw.py`, `drift/t3sw_robust.py` | `t3sw_msturing.json`, `t3sw_robust.json`, `t3sw_robustness.png` |
| 4. Quake (optional) | `drift/quake_t3sw.py` | `quake_t3sw.json` |
| 5. Figures | `drift/make_paper_figs.py`, `drift/make_paper_figs2.py` | `fig_regime_map`, `fig_lever_region`, `fig_synth_tco`, `fig_t3sw_{bneeded,interleave,tco}` |

The index is a k-means router with a flat or HNSW index in each leaf. The variants compared are
incremental re-centring, splitting large leaves, a flat index, and a full re-clustering, which is
the reference for rebuild quality. `recipes.yaml` holds the fixed hyperparameters used in steps 1
and 2. `g4_bneeded_vs_turnover.png` is drawn from `matched_rerun_*.json` and `t3sw_msturing.json`
and is shipped as an image.

Quake needs its own conda environment because it builds a C++ extension:

```bash
git clone https://github.com/marius-team/quake
conda env create -f quake/environments/ubuntu-cpu/conda.yaml   # creates quake-env
conda activate quake-env
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install "cmake>=3.24" ninja pybind11
conda install -y -c conda-forge libstdcxx-ng gxx_linux-64 numactl
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
export CPATH=$CONDA_PREFIX/include:$CPATH
export CMAKE_POLICY_VERSION_MINIMUM=3.5
( cd quake && pip install --no-build-isolation . )
python -c "import quake; print('ok')"
QUAKE=1 ./reproduce.sh      # from this repository, after step 3 has cached its ground truth
```

`quake_t3sw.py` reads the ground truth cached by step 3 (`results/t3sw_gt/`) and sets
`batched_scan=False`, because the batched path crashed with heap corruption at this scale on CPU.
