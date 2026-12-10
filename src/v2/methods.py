"""v2 maintenance policies for a flat partition under a sliding-window stream.

Each policy subclasses core.Partition and implements maintain(step). All work is charged to
maint_dc (distance computations) and moved (vectors whose cell changed).

  Static        no maintenance (stale centroids; inserts routed to the nearest stale centroid)
  Recluster     full k-means from scratch + full re-assignment every `every` steps (reference R)
  Refresh       centroid <- mean of its live members; nothing is moved (router-only)
  Lloyd         Refresh followed by one full nearest-centroid re-assignment pass (warm Lloyd step)
  SplitMerge    size-triggered split (2-means) / merge of cells, LIRE/Quake/GTI style
  DeDrift       recluster the union of the largest and the smallest cells (Baranchuk et al. 2023)
"""
from __future__ import annotations
import numpy as np
from core import Partition, Timer, kmeans, nearest


class Static(Partition):
    label = "static"


class Recluster(Partition):
    label = "recluster"

    def __init__(self, *a, every=1, **kw):
        super().__init__(*a, **kw)
        self.every = int(every)

    def maintain(self, step):
        if step % self.every:
            return
        with Timer(self):
            x = self.live()
            nl = self.nlist
            self.cent, n_used = kmeans(x, nl, niter=10, seed=step)
            new = nearest(self.cent, x)
            self.maint_dc += 10.0 * n_used * nl + float(x.shape[0]) * nl
            self.moved += int(x.shape[0])            # fresh clustering: every posting list rewritten
            self.assign[self.lo:self.hi] = new


def _means(x, a, nl, old):
    """Mean of members per cell; empty cells keep their old centroid."""
    cnt = np.bincount(a, minlength=nl).astype(np.float64)
    s = np.zeros((nl, x.shape[1]), np.float64)
    for j in range(x.shape[1]):                      # column-wise bincount: no (n,d) temp
        s[:, j] = np.bincount(a, weights=x[:, j], minlength=nl)
    c = old.copy()
    nz = cnt > 0
    c[nz] = (s[nz] / cnt[nz, None]).astype(np.float32)
    return c


class Refresh(Partition):
    """Router-only re-centering. In a real system the per-cell sum/count are maintained
    incrementally at O(d) per insert/delete, so we charge no distance computations."""
    label = "refresh"

    def maintain(self, step):
        with Timer(self):
            self.cent = _means(self.live(), self.live_assign(), self.nlist, self.cent)


class Lloyd(Partition):
    label = "lloyd1"

    def __init__(self, *a, iters=1, every=1, **kw):
        super().__init__(*a, **kw)
        self.iters, self.every = int(iters), int(every)

    def maintain(self, step):
        if step % self.every:
            return
        with Timer(self):
            x = self.live()
            for _ in range(self.iters):
                a = self.live_assign()
                self.cent = _means(x, a, self.nlist, self.cent)
                new = nearest(self.cent, x)
                self.maint_dc += float(x.shape[0]) * self.nlist
                self.moved += int((new != a).sum())
                self.assign[self.lo:self.hi] = new


class SplitMerge(Partition):
    """Split cells larger than hi_mult * mean by 2-means; dissolve cells smaller than
    lo_mult * mean into their nearest surviving centroids. nlist floats."""
    label = "splitmerge"

    def __init__(self, *a, hi_mult=2.0, lo_mult=0.25, **kw):
        super().__init__(*a, **kw)
        self.hi_mult, self.lo_mult = hi_mult, lo_mult
        self.target = (self.hi - self.lo) / self.nlist

    def maintain(self, step):
        with Timer(self):
            x = self.live()
            a = self.live_assign().copy()
            sizes = np.bincount(a, minlength=self.nlist)
            cent = [c for c in self.cent]
            order = np.argsort(a, kind="stable")
            bounds = np.searchsorted(a[order], np.arange(self.nlist + 1))
            for c in np.where(sizes > self.hi_mult * self.target)[0]:
                mem = order[bounds[c]:bounds[c + 1]]
                cc, n_used = kmeans(x[mem], 2, niter=10, seed=step)
                side = nearest(cc, x[mem])
                self.maint_dc += 10.0 * n_used * 2 + 2.0 * mem.size
                cent[c] = cc[0]
                cent.append(cc[1])
                a[mem[side == 1]] = len(cent) - 1
                self.moved += int(mem.size)          # both halves are rewritten
            cent = np.stack(cent).astype(np.float32)
            sizes = np.bincount(a, minlength=cent.shape[0])
            small = sizes < self.lo_mult * self.target
            if small.any() and (~small).sum() > 1:
                keep = np.where(~small)[0]
                remap = np.full(cent.shape[0], -1, np.int32)
                remap[keep] = np.arange(keep.size, dtype=np.int32)
                cent = cent[keep]
                orphan = np.where(small[a])[0]
                a = remap[a]
                if orphan.size:
                    a[orphan] = nearest(cent, x[orphan])
                    self.maint_dc += float(orphan.size) * cent.shape[0]
                    self.moved += int(orphan.size)
            self.cent = cent
            self.assign[self.lo:self.hi] = a


class DeDrift(Partition):
    """DeDrift-style update: pool the k_big largest and k_small smallest cells and re-run
    k-means with k_big + k_small centroids on the pooled vectors (warm-started)."""
    label = "dedrift"

    def __init__(self, *a, frac=0.05, **kw):
        super().__init__(*a, **kw)
        self.frac = frac

    def maintain(self, step):
        with Timer(self):
            x = self.live()
            a = self.live_assign().copy()
            nl = self.nlist
            m = max(1, int(self.frac * nl))
            sizes = np.bincount(a, minlength=nl)
            o = np.argsort(sizes)
            sel = np.unique(np.concatenate([o[:m], o[-m:]]))
            mask = np.zeros(nl, bool)
            mask[sel] = True
            mem = np.where(mask[a])[0]
            if mem.size < 40 * sel.size:
                return
            cc, n_used = kmeans(x[mem], sel.size, niter=10, seed=step, init=self.cent[sel])
            loc = nearest(cc, x[mem])
            self.maint_dc += 10.0 * n_used * sel.size + float(mem.size) * sel.size
            new = sel[loc].astype(np.int32)
            self.moved += int((new != a[mem]).sum())
            a[mem] = new
            self.cent[sel] = cc
            self.assign[self.lo:self.hi] = a


class Relocate(Partition):
    """Paired split/merge at fixed nlist ("centroid relocation").

    Every oversized cell (size > hi * mean) asks for round(size/mean) - 1 extra centroids. The
    extra centroids are taken from the smallest cells (size < lo * mean), whose few members are
    dissolved into their nearest surviving cells; each oversized cell is then re-clustered locally
    into (1 + extra) cells. nlist never changes, so splitting cannot fragment the index and
    merging cannot collapse it. Only the oversized cells and the donors are touched.
    """
    label = "relocate"

    def __init__(self, *a, hi=2.0, lo=0.5, refresh=True, **kw):
        super().__init__(*a, **kw)
        self.hi_mult, self.lo_mult, self.do_refresh = hi, lo, refresh

    def maintain(self, step):
        with Timer(self):
            x = self.live()
            a = self.live_assign().copy()
            K = self.nlist
            target = x.shape[0] / K
            sizes = np.bincount(a, minlength=K)
            want = np.where(sizes > self.hi_mult * target,
                            np.round(sizes / target).astype(np.int64) - 1, 0)
            order = np.argsort(sizes, kind="stable")
            donors = [int(c) for c in order if sizes[c] < self.lo_mult * target and want[c] == 0]
            need = int(want.sum())
            donors = donors[:need]
            if donors:
                # hand the available centroids to the largest cells first
                grant = np.zeros(K, np.int64)
                left = len(donors)
                for c in np.argsort(-sizes, kind="stable"):
                    if left == 0 or want[c] == 0:
                        break
                    grant[c] = min(int(want[c]), left)
                    left -= int(grant[c])
                dmask = np.zeros(K, bool)
                dmask[donors] = True
                keep = np.where(~dmask)[0]
                orphan = np.where(dmask[a])[0]
                if orphan.size:
                    a[orphan] = keep[nearest(self.cent[keep], x[orphan])]
                    self.maint_dc += float(orphan.size) * keep.size
                    self.moved += int(orphan.size)
                srt = np.argsort(a, kind="stable")
                bounds = np.searchsorted(a[srt], np.arange(K + 1))
                free = list(donors)
                for c in np.where(grant > 0)[0]:
                    mem = srt[bounds[c]:bounds[c + 1]]
                    k = int(grant[c]) + 1
                    cc, n_used = kmeans(x[mem], k, niter=10, seed=step)
                    loc = nearest(cc, x[mem])
                    self.maint_dc += 10.0 * n_used * k + float(mem.size) * k
                    slots = np.array([c] + [free.pop() for _ in range(k - 1)], np.int32)
                    self.cent[slots] = cc
                    a[mem] = slots[loc]
                    self.moved += int((loc != 0).sum())
                self.assign[self.lo:self.hi] = a
            if self.do_refresh:
                self.cent = _means(x, self.live_assign(), K, self.cent)


EXTRA = {
    "relocate": lambda *a, **kw: Relocate(*a, **kw),
    "relocate_norefresh": lambda *a, **kw: Relocate(*a, refresh=False, **kw),
    "lloyd2": lambda *a, **kw: Lloyd(*a, iters=2, **kw),
}


class LocalLloyd(Relocate):
    """Relocate + neighbour-restricted Lloyd on dirty cells.

    A cell is dirty when its live size moved by more than `delta` (relative) since it was last
    cleaned, or when the relocation step touched it. Members of dirty cells (and of their `ring`
    nearest cells) are re-assigned among the `r` centroids nearest to their current cell, instead
    of among all nlist centroids as a global Lloyd pass would. Cost is therefore proportional to
    the churned mass times r, not to n * nlist.
    """
    label = "locallloyd"

    def __init__(self, *a, r=16, ring=4, delta=0.2, relocate=True, churn=0, **kw):
        super().__init__(*a, **kw)
        self.r, self.ring, self.delta, self.do_relocate = int(r), int(ring), float(delta), relocate
        self.clean_size = self.sizes().astype(np.float64)
        # churn=1: a cell is dirty when (inserts + deletes) since its last clean exceed delta * size,
        # which also catches cells whose content was replaced without a net size change.
        self.use_churn = bool(churn)
        self.churn = np.zeros(self.nlist, np.float64)

    def advance(self, ins, dele):
        gone = self.assign[dele]
        self.churn += np.bincount(gone[gone >= 0], minlength=self.nlist)
        super().advance(ins, dele)
        self.churn += np.bincount(self.assign[ins], minlength=self.nlist)

    def maintain(self, step):
        K = self.nlist
        before = self.live_assign().copy()
        if self.do_relocate:
            Relocate.maintain(self, step)
        else:
            with Timer(self):
                self.cent = _means(self.live(), self.live_assign(), K, self.cent)
        with Timer(self):
            x = self.live()
            a = self.live_assign().copy()
            sizes = np.bincount(a, minlength=K).astype(np.float64)
            touched = np.zeros(K, bool)
            ch = before != a
            touched[np.unique(a[ch])] = True
            touched[np.unique(before[ch])] = True
            signal = self.churn if self.use_churn else np.abs(sizes - self.clean_size)
            dirty = touched | (signal > self.delta * np.maximum(self.clean_size, 1.0))
            if not dirty.any():
                return
            import faiss
            cq = faiss.IndexFlatL2(self.d)
            cq.add(np.ascontiguousarray(self.cent))
            _, nbr = cq.search(np.ascontiguousarray(self.cent), min(K, self.r + 1))
            self.maint_dc += float(K) * K
            scope = dirty.copy()
            scope[np.unique(nbr[dirty][:, :self.ring + 1])] = True
            srt = np.argsort(a, kind="stable")
            bounds = np.searchsorted(a[srt], np.arange(K + 1))
            cn = (self.cent.astype(np.float64) ** 2).sum(1)
            new = a.copy()
            for c in np.where(scope)[0]:
                mem = srt[bounds[c]:bounds[c + 1]]
                if mem.size == 0:
                    continue
                cand = nbr[c]
                dist = cn[cand][None, :] - 2.0 * (x[mem] @ self.cent[cand].T)
                new[mem] = cand[np.argmin(dist, axis=1)]
                self.maint_dc += float(mem.size) * cand.size
            self.moved += int((new != a).sum())
            self.assign[self.lo:self.hi] = new
            self.cent = _means(x, new, K, self.cent)
            ns = np.bincount(new, minlength=K).astype(np.float64)
            self.clean_size[scope] = ns[scope]
            self.churn[scope] = 0.0


EXTRA.update({
    "locallloyd": lambda *a, **kw: LocalLloyd(*a, **kw),
    "ll_norelocate": lambda *a, **kw: LocalLloyd(*a, relocate=False, **kw),
})
