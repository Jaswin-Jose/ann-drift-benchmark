"""Unified drift+query workload generator (Step 0).

TWO INDEPENDENT AXES (OPEN-6 reconciliation — kept explicit):
  * turnover    = cumulative fraction of the live set replaced (the 5%->100% sweep / G3 axis).
                  Position along the stream. Drives the live-set trajectory and thus GT.
  * update_rate = churn velocity = #updates per unit query volume. Sets how stale the index
                  gets between checkpoints and how often a periodic-rebuild baseline (C1) must
                  rebuild. Here it maps to queries_per_checkpoint = inserts_per_ckpt / update_rate.
  These are orthogonal: turnover is "how far through the cycling we are"; update_rate is "how
  fast churn arrives relative to queries". The TCO-vs-C1 break-even (G6) sweeps update_rate.

DATA STREAM (data-drift axis): sliding FIFO window of `live_size` vectors over the dataset base.
  R_d vectors are HELD OUT of the initial live set (R_d "starts sparse") and injected over the
  trace so R_d mass grows ~linearly; the remaining insert budget is filled from a held-out churn
  pool; the oldest live vector is deleted per insert. The live-id set at checkpoint i is an O(1)
  slice of a precomputed id sequence S: live(i) = S[C_i : C_i + live_size].
  (With only 1M total vectors, live_size<=n_base/2 is required to sustain up to 100% turnover —
  see WorkloadConfig.live_size and the validation feasibility note.)

QUERY STREAM (query-drift axis, decoupled from inserts): real test queries partitioned by region
  (OPEN-2: resample-WITH-REPLACEMENT when a region's distinct pool is exhausted — a hot region is
  repeated queries; we do NOT synthesize). Query mass into the hot region rises over the trace.
  rho mixes the hot region between R_q (rho=0, decoupled) and R_d (rho=1, queries follow data=null).

GT NOTE: ground truth is computed for ALL test queries vs the live set at each checkpoint, so it
  depends only on (dataset, data-stream config, checkpoint) — NOT on rho or the query schedule.
  The query schedule only *weights* which precomputed GT rows are scored => GT is shared across
  all rho values, all query schedules, all arms, and all seeds. (See groundtruth.py.)
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
import hashlib, json
import numpy as np
from regions import RegionModel, fit_regions

# update_rate = churn velocity in **updates per query** (float). Gate-2 sweeps it ANALYTICALLY in
# the aggregator (it scales query volume only, not the live set or recall), so the G6 break-even
# curve is composed from ONE run per arm. Grid includes query-heavy points (<1) so the crossover
# (where periodic rebuild amortizes and can win) is *observed*, not assumed.


@dataclass
class WorkloadConfig:
    dataset: str = "sift1m"
    trace: str = "data_drift"          # data_drift (T1) | query_drift (T2) | real (T3, later)
    nlist: int = 1000
    rd_mass: float = 0.05
    rq_mass: float = 0.05
    separation: str = "far"            # near | mid | far
    rho: float = 0.0                   # 0 = R_q/R_d decoupled ; 1 = queries follow data (null)
    live_frac: float = 0.45            # live_size = live_frac * n_base (<=0.5 for 100% turnover)
    turnover_max: float = 1.0
    n_checkpoints: int = 20            # every 5% turnover
    update_rate: float = 4.0           # churn velocity (updates/query); G2 query-volume only
    query_hot_baseline: float = 0.10   # initial query mass into the hot region
    query_hot_peak: float = 0.60       # final query mass into the hot region
    max_query_batch: int = 4000        # cap on per-checkpoint query *volume* (for tractability)
    seed: int = 0                      # WORKLOAD seed (stream/query determinism); != index seed

    def state_key(self) -> str:
        """Hash of the fields that determine the live-set trajectory (=> the GT). Excludes rho,
        query_hot_*, max_query_batch, update_rate: those affect queries/volume, not the live set."""
        keys = ["dataset", "trace", "nlist", "rd_mass", "rq_mass", "separation",
                "live_frac", "turnover_max", "n_checkpoints", "seed"]
        d = {k: getattr(self, k) for k in keys}
        return hashlib.sha1(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]


class Workload:
    def __init__(self, base: np.ndarray, test: np.ndarray, cfg: WorkloadConfig,
                 regions: RegionModel | None = None):
        self.base, self.test, self.cfg = base, test, cfg
        self.n_base = base.shape[0]
        self.live_size = int(cfg.live_frac * self.n_base)
        self.regions = regions or fit_regions(
            base, cfg.nlist, cfg.rd_mass, cfg.rq_mass, cfg.separation, seed=cfg.seed)
        self._build_stream()
        self._partition_queries()

    # ---- data stream ----
    def _build_stream(self):
        cfg = self.cfg
        rng = np.random.default_rng(cfg.seed)
        base_region = self.regions.region_of(self.base)          # 0 rest,1 R_d,2 R_q
        rd_ids = np.where(base_region == 1)[0]
        non_rd = np.where(base_region != 1)[0]
        rng.shuffle(rd_ids); rng.shuffle(non_rd)

        L = self.live_size
        if L > non_rd.size:
            L = non_rd.size
            self.live_size = L
        L0 = non_rd[:L]                                           # initial live (R_d starts empty)
        churn_pool = non_rd[L:]                                  # held-out non-R_d for turnover
        total_inserts = int(round(cfg.turnover_max * L))

        # interleave R_d inserts evenly across the stream so R_d mass grows ~linearly
        insert_ids = np.empty(total_inserts, dtype=np.int64)
        rd_take = min(rd_ids.size, total_inserts)
        # positions (within the stream) that receive an R_d vector
        rd_pos = np.floor(np.linspace(0, total_inserts, rd_take, endpoint=False)).astype(int)
        is_rd = np.zeros(total_inserts, bool); is_rd[np.unique(rd_pos)] = True
        rd_take = int(is_rd.sum())
        n_churn_needed = total_inserts - rd_take
        self.churn_short = max(0, n_churn_needed - churn_pool.size)
        churn_seq = churn_pool
        if self.churn_short > 0:                                 # not enough held-out -> recycle
            churn_seq = np.concatenate([churn_pool,
                                        churn_pool[rng.integers(0, churn_pool.size, self.churn_short)]])
        ri = ci = 0
        for p in range(total_inserts):
            if is_rd[p] and ri < rd_take:
                insert_ids[p] = rd_ids[ri]; ri += 1
            else:
                insert_ids[p] = churn_seq[ci]; ci += 1
        self.S = np.concatenate([L0, insert_ids])                # id sequence; live(i)=S[C_i:C_i+L]
        self.total_inserts = total_inserts
        self._base_region = base_region

    def state_key(self) -> str:
        """Content-based key for GT: hashes the ACTUAL live-id sequence S + region labels, not
        just the config — so the GT cache can never collide if regions/stream differ (e.g. from
        k-means float-nondeterminism). rho / query-schedule are NOT in S => GT is shared across
        them. Persisting regions (region_cache) makes this stable across runs/arms/seeds."""
        h = hashlib.sha1()
        h.update(self.cfg.state_key().encode())
        h.update(self.S.tobytes())
        h.update(np.ascontiguousarray(self.regions.cell_label).tobytes())
        return h.hexdigest()[:16]

    def checkpoints(self):
        cfg = self.cfg
        return [(i, (i + 1) / cfg.n_checkpoints) for i in range(cfg.n_checkpoints)]

    def live_ids_at(self, i: int) -> np.ndarray:
        frac = (i + 1) / self.cfg.n_checkpoints
        Ci = int(round(frac * self.total_inserts))
        return self.S[Ci: Ci + self.live_size]

    def initial_live(self) -> np.ndarray:
        """Live set BEFORE checkpoint 0 (S[0:L]); the arm is built on this."""
        return self.S[: self.live_size]

    def delta(self, i: int):
        """(insert_ids, delete_ids) advancing the sliding window from the state before checkpoint
        i to checkpoint i. Window slides C_prev->C_i: new = S[C_prev+L : C_i+L], gone = S[C_prev:C_i]."""
        L, n, tot = self.live_size, self.cfg.n_checkpoints, self.total_inserts
        Ci = int(round(((i + 1) / n) * tot))
        Cprev = int(round((i / n) * tot)) if i > 0 else 0
        return self.S[Cprev + L: Ci + L], self.S[Cprev: Ci]

    def live_region_mass(self, i: int) -> dict:
        reg = self._base_region[self.live_ids_at(i)]
        n = reg.size
        return {"rest": float((reg == 0).mean()), "R_d": float((reg == 1).mean()),
                "R_q": float((reg == 2).mean()), "n_live": int(n)}

    # ---- query stream ----
    def _partition_queries(self):
        qreg = self.regions.region_of(self.test)
        self.q_by_region = {0: np.where(qreg == 0)[0], 1: np.where(qreg == 1)[0],
                            2: np.where(qreg == 2)[0]}
        self.query_region = qreg
        self.distinct_query_counts = {self.regions.LABELS[r]: int(self.q_by_region[r].size)
                                      for r in (0, 1, 2)}

    def inserts_per_checkpoint(self):
        return self.total_inserts / self.cfg.n_checkpoints

    def queries_per_checkpoint(self):
        v = self.inserts_per_checkpoint() / float(self.cfg.update_rate)
        return int(min(self.cfg.max_query_batch, max(1, round(v))))

    def query_batch(self, i: int):
        """Return (test_indices_with_repeats, region_codes) for checkpoint i.

        Hot-region query mass rises over the trace; rho mixes the hot region between R_q (rho=0)
        and R_d (rho=1). Resample WITH REPLACEMENT within a region (OPEN-2)."""
        cfg = self.cfg
        rng = np.random.default_rng((cfg.seed << 8) ^ i)         # per-checkpoint determinism
        t = (i + 1) / cfg.n_checkpoints
        hot_frac = cfg.query_hot_baseline + (cfg.query_hot_peak - cfg.query_hot_baseline) * t
        m = self.queries_per_checkpoint()

        # hot region = R_q with prob (1-rho), R_d with prob rho (mixed per-query)
        def draw(region_code, k):
            pool = self.q_by_region[region_code]
            if pool.size == 0:                                   # fall back to global if region empty
                pool = np.arange(self.test.shape[0])
            return pool[rng.integers(0, pool.size, k)]

        n_hot = int(round(hot_frac * m))
        # split hot between R_q / R_d by rho
        n_hot_rd = int(round(cfg.rho * n_hot)); n_hot_rq = n_hot - n_hot_rd
        n_rest = m - n_hot
        idx = np.concatenate([draw(2, n_hot_rq), draw(1, n_hot_rd), draw(0, n_rest)])
        rng.shuffle(idx)
        return idx, self.query_region[idx]
