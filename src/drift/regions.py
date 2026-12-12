"""Region model for the drift experiments.

Regions are unions of k-means router cells (the same kind of partition as the static hybrid
index), grown to a target **mass fraction** (R_d ≈ R_q ≈ 5 %). We use groups of cells rather
than single cells because single cells are dominated by noise on GIST. Two well-separated
region sets are defined:

  R_d (data-drift)  : starts sparse/empty; the insert stream populates it over the trace.
  R_q (query-drift) : already populated, data-stable; its *query* mass rises over the trace.
  rest              : everything else.

Separation between R_d and R_q is a knob (near/mid/far): R_d's seed cell is chosen at a
quantile of the centroid-distance distribution from R_q's seed. region_of() labels any vector
or query by its nearest centroid's region.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import faiss

SEP_QUANTILE = {"near": 0.25, "mid": 0.50, "far": 0.90}


def save_regions(rm, path):
    import numpy as _np
    _np.savez(path, centroids=rm.centroids, cell_label=rm.cell_label, rd_cells=rm.rd_cells,
              rq_cells=rm.rq_cells, nlist=rm.nlist, rd_mass=rm.rd_mass, rq_mass=rm.rq_mass,
              separation=rm.separation)


def load_regions(path):
    import numpy as _np
    z = _np.load(path, allow_pickle=True)
    return RegionModel(centroids=z["centroids"], cell_label=z["cell_label"],
                       rd_cells=z["rd_cells"], rq_cells=z["rq_cells"], nlist=int(z["nlist"]),
                       rd_mass=float(z["rd_mass"]), rq_mass=float(z["rq_mass"]),
                       separation=str(z["separation"]))


@dataclass
class RegionModel:
    centroids: np.ndarray          # (nlist, d) float32
    cell_label: np.ndarray         # (nlist,) -> 0 rest, 1 R_d, 2 R_q
    rd_cells: np.ndarray           # int cell ids
    rq_cells: np.ndarray
    nlist: int
    rd_mass: float                 # realized base-mass fraction
    rq_mass: float
    separation: str
    _quantizer: object = None      # IndexFlatL2 over centroids (lazy)

    LABELS = {0: "rest", 1: "R_d", 2: "R_q"}

    def _q(self):
        if self._quantizer is None:
            q = faiss.IndexFlatL2(self.centroids.shape[1])
            q.add(np.ascontiguousarray(self.centroids, dtype=np.float32))
            self._quantizer = q
        return self._quantizer

    def cell_of(self, X: np.ndarray) -> np.ndarray:
        _, c = self._q().search(np.ascontiguousarray(X, dtype=np.float32), 1)
        return c.reshape(-1)

    def region_of(self, X: np.ndarray) -> np.ndarray:
        """-> array of region codes (0 rest, 1 R_d, 2 R_q) per row of X."""
        return self.cell_label[self.cell_of(X)]


def fit_regions(base: np.ndarray, nlist: int, rd_mass=0.05, rq_mass=0.05,
                separation="far", seed=0, kmeans_iter=25, train_sample=256000,
                centroids=None) -> RegionModel:
    """Fit (or reuse) a k-means partition and grow R_d/R_q to target mass fractions.

    Pass `centroids` to skip k-means and reuse a saved partition across mass/separation
    configs (one k-means per dataset, many region configs)."""
    d = base.shape[1]
    rng = np.random.default_rng(seed)
    n = base.shape[0]
    if centroids is None:
        train = base if train_sample >= n else np.ascontiguousarray(
            base[rng.choice(n, size=train_sample, replace=False)])
        km = faiss.Kmeans(d, nlist, niter=kmeans_iter, seed=int(seed), verbose=False,
                          max_points_per_centroid=10_000_000)
        km.train(train)
        centroids = km.centroids.reshape(nlist, d).astype(np.float32)
    else:
        centroids = np.ascontiguousarray(centroids, dtype=np.float32)
        nlist = centroids.shape[0]

    rm = RegionModel(centroids=centroids, cell_label=np.zeros(nlist, np.int8),
                     rd_cells=np.array([], int), rq_cells=np.array([], int),
                     nlist=nlist, rd_mass=0.0, rq_mass=0.0, separation=separation)
    cells = rm.cell_of(base)                       # (n,) base->cell
    cell_mass = np.bincount(cells, minlength=nlist).astype(float)
    mass_frac = cell_mass / cell_mass.sum()

    # centroid-centroid distances (for growing regions by proximity + separation)
    cc = faiss.IndexFlatL2(d); cc.add(centroids)
    D, I = cc.search(centroids, nlist)             # sorted neighbors of each cell

    def grow(seed_cell, target, exclude):
        order = I[seed_cell]                       # cells nearest->farthest from seed
        chosen, m = [], 0.0
        for c in order:
            if c in exclude:
                continue
            chosen.append(int(c)); m += mass_frac[c]
            if m >= target:
                break
        return np.array(chosen, int), m

    # R_q seed: a dense, central-ish cell (median mass among non-trivial cells)
    nontrivial = np.where(cell_mass > 0)[0]
    rq_seed = int(nontrivial[np.argsort(cell_mass[nontrivial])[len(nontrivial)//2]])
    rq_cells, rq_realized = grow(rq_seed, rq_mass, exclude=set())

    # R_d seed: far from R_q seed by the separation quantile of centroid distance
    dist_from_rq = D[rq_seed]                      # distances to rq_seed's neighbor order
    order_from_rq = I[rq_seed]
    qi = int(SEP_QUANTILE[separation] * (nlist - 1))
    rd_seed = int(order_from_rq[qi])
    if rd_seed in set(rq_cells.tolist()):
        # nudge outward until disjoint
        for c in order_from_rq[qi:]:
            if c not in set(rq_cells.tolist()):
                rd_seed = int(c); break
    rd_cells, rd_realized = grow(rd_seed, rd_mass, exclude=set(rq_cells.tolist()))

    lab = np.zeros(nlist, np.int8)
    lab[rd_cells] = 1
    lab[rq_cells] = 2
    rm.cell_label = lab
    rm.rd_cells, rm.rq_cells = rd_cells, rq_cells
    rm.rd_mass, rm.rq_mass = float(rd_realized), float(rq_realized)
    return rm
