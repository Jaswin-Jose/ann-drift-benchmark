"""Per-region metrics + TCO accumulators for the drift experiments.

Recall is reported per region {R_d, R_q, rest} and globally; the per-region split shows where
drift hurts. TCO integrates maintenance cost + query-tax-weighted query time over the turnover
sweep, for comparison against C1 (periodic global rebuild) at its best rebuild interval, as a
function of update_rate (the axis on which the break-even point is read). Turnover (position)
and update_rate (velocity) are kept as separate axes throughout.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np


def per_region_recall(returned: np.ndarray, gt: np.ndarray, query_region: np.ndarray,
                      k: int = 10) -> dict:
    """returned,gt: (nq,>=k) base-index ids; query_region: (nq,) codes 0 rest/1 R_d/2 R_q."""
    nq = returned.shape[0]
    pq = np.empty(nq)
    r, g = returned[:, :k], gt[:, :k]
    for i in range(nq):
        pq[i] = np.intersect1d(r[i], g[i]).size / k
    code = {"rest": 0, "R_d": 1, "R_q": 2}
    out = {"global": float(pq.mean())}
    for name, c in code.items():
        m = query_region == c
        out[name] = float(pq[m].mean()) if m.any() else None
        out[name + "_n"] = int(m.sum())
    return out


@dataclass
class TCOAccumulator:
    """Integrate cost over the turnover sweep at a fixed update_rate. Cost currency = seconds.

    total = sum(maintenance_s) + sum(query_time_s)   [the arm's lower QPS is charged as query time]
    Compare arms by total at a fixed recall floor; compare vs C1(N*) via best_c1_tco().
    """
    update_rate: str = "med"
    recall_floor: float = 0.90
    maintenance_s: float = 0.0
    query_time_s: float = 0.0
    n_queries: int = 0
    per_checkpoint: list = field(default_factory=list)

    def add_checkpoint(self, turnover: float, maintenance_s: float, query_time_s: float,
                       n_queries: int, recall_global: float):
        self.maintenance_s += maintenance_s
        self.query_time_s += query_time_s
        self.n_queries += n_queries
        self.per_checkpoint.append({"turnover": turnover, "maintenance_s": maintenance_s,
                                    "query_time_s": query_time_s, "n_queries": n_queries,
                                    "recall_global": recall_global})

    @property
    def total_s(self):
        return self.maintenance_s + self.query_time_s


def best_c1_tco(rebuild_cost_s: float, per_query_time_s: float, total_queries: int,
                total_updates: int, rebuild_intervals: list[int]) -> dict:
    """C1 = flat HNSW + periodic global rebuild. For each candidate rebuild interval N (updates
    between rebuilds), TCO = (#rebuilds)*rebuild_cost + total_queries*per_query_time. Return the
    interval N* minimizing TCO (the cost the partitioned arms have to beat). (Recall-floor feasibility of each N is
    checked separately by the caller against measured recall decay.)"""
    best = None
    for N in rebuild_intervals:
        n_rebuilds = max(1, int(np.ceil(total_updates / N)))
        tco = n_rebuilds * rebuild_cost_s + total_queries * per_query_time_s
        if best is None or tco < best["tco_s"]:
            best = {"N": N, "n_rebuilds": n_rebuilds, "tco_s": float(tco)}
    return best
