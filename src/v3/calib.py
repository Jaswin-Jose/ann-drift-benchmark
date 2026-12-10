"""v3 stage 2: stopping rules, conformal risk control at state 0, and online recalibration from
audited queries, replayed exactly on the profiles written by profiles.py.

Rules (each is a per-query score u_q(g), made non-increasing in the probe count g; the query stops
at the first grid probe count with u_q(g) <= theta, so a larger theta means less probing):
  fixed     u = -g                               one probe count for every query
  ratio     u = -d_{g+1}/d_1                     stop when the next centroid is (1+eps) times farther
                                                 than the nearest one (SPANN-style pruning)
  conann    u = -[(1 - (r_k(g)/D)^2) + lam (g - k_reg)^+]   ConANN-style: normalised distance to the
                                                 k-th result so far plus a RAPS-style rank penalty;
                                                 lam, k_reg tuned on 1000 extra queries at state 0
  learned   u = predicted miss fraction          gradient-boosted regressor on routing and
                                                 intermediate-result features, trained at state 0

Calibration
  crc       threshold from conformal risk control on the state-0 calibration set, then frozen
  oracle    per state, the threshold with risk <= alpha on that state's own served queries
  online    alpha_t+1 = min(1, alpha_t + kappa (alpha - loss_t)) on each audited query; the threshold
            is the state-0 calibration curve read at level alpha_t
  window    conformal risk control recomputed on the last m audited queries

Time is counted in audits: a state receives A audits, the threshold is constant between two audits,
and the risk in force is the exact mean over the state's served queries at that threshold.

argv   --dataset sift_cluh --nlist 1024 --seed 0 [--policies ...] [--regimes stat,track] [--alphas 0.1,0.05]
in     results/v3_prof/<dataset>_nl<K>_seed<s>/
out    results/v3/<dataset>_nl<K>_seed<s>.json
"""
from __future__ import annotations
import argparse
import itertools
import json
import os
import time
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

K_NN = 10
N_CAND = 2048
A_LIST = (30, 100, 300, 1000, 3000)
KAPPAS = (0.002, 0.005, 0.01, 0.02, 0.05)
WIN_A = (100, 300, 1000)
WIN_M = (100, 300, 1000)
N_SEEDS = 10
CONANN_LAM = (0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2)
CONANN_KREG = (0, 2, 5, 10, 20, 50)
FIELDS = ("miss", "dlast", "dnext", "cum", "rk", "pmiss0", "pmiss1", "pmiss2")


def block(z, key, sl=slice(None)):
    return {f: z[f"{key}_{f}"][sl] for f in FIELDS}


# ---------------------------------------------------------------- rules
def finish(U):
    U = np.minimum.accumulate(U.astype(np.float64), axis=1)
    U[:, -1] = -np.inf                       # probing every cell is exact: always stop there
    return U


def feats(b, grid, n_live, d1_scale):
    """Features of (query, probe count g); all are known to the index after probing g cells."""
    n, G = b["miss"].shape
    d1 = np.maximum(b["dlast"][:, :1].astype(np.float64), 1e-12)
    bc = lambda v: np.broadcast_to(v, (n, G))
    rk = b["rk"].astype(np.float64)
    cols = [bc(np.log(grid.astype(np.float64))[None, :]),
            b["dlast"] / d1,
            np.minimum(b["dnext"] / d1, 1e3),
            bc(d1 / d1_scale),
            b["cum"] / float(n_live),
            rk / d1,
            np.minimum((b["dnext"] - d1) / (2 * np.maximum(rk, 1e-12)), 1e3),
            bc(rk[:, :1] / d1)]
    for v in (2, 4, 16, 64):
        cols.append(bc(b["dlast"][:, [int(np.searchsorted(grid, v))]] / d1))
    return np.stack(cols, -1).reshape(n * G, len(cols))


def fit_learned(b, grid, n_live):
    scale = float(np.median(b["dlast"][:, 0]))
    m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.1, max_leaf_nodes=31,
                                      min_samples_leaf=50, random_state=0)
    m.fit(feats(b, grid, n_live, scale), (b["miss"] / K_NN).reshape(-1))
    return m, scale


def make_rule(name, grid, diag, par=None):
    """Returns f(block, n_live) -> U (n,|G|)."""
    if name == "fixed":
        return lambda b, nl: finish(-np.broadcast_to(grid.astype(np.float64), b["miss"].shape))
    if name == "ratio":
        return lambda b, nl: finish(-(b["dnext"] / np.maximum(b["dlast"][:, :1], 1e-12)))
    if name == "conann":
        lam, kreg = par

        def f(b, nl):
            s = (1.0 - (b["rk"].astype(np.float64) / diag) ** 2) + lam * np.maximum(grid - kreg, 0)[None, :]
            return finish(np.where(np.isnan(s), np.inf, -s))
        return f
    if name == "learned":
        model, scale = par
        return lambda b, nl: finish(model.predict(feats(b, grid, nl, scale)).reshape(b["miss"].shape))
    raise KeyError(name)


# ---------------------------------------------------------------- tables on a candidate grid
def candidates(U):
    v = U[np.isfinite(U)]
    c = np.unique(np.quantile(v, np.linspace(0, 1, N_CAND)))
    return np.concatenate([[-np.inf], c])


def stop_idx(U, C):
    """(n,|C|) grid index at which each query stops under each candidate threshold."""
    negC = -C
    out = np.empty((U.shape[0], C.size), np.int16)
    for q in range(U.shape[0]):
        out[q] = np.searchsorted(-U[q], negC, side="left")
    return np.minimum(out, U.shape[1] - 1)


def tables(U, b, C, nlist, grid):
    idx = stop_idx(U, C)
    ar = np.arange(U.shape[0])[:, None]
    L = b["miss"][ar, idx]
    return {"L": L, "R": L.mean(0) / K_NN, "cost": b["cum"][ar, idx].mean(0) + nlist,
            "probes": grid[idx].mean(0),
            "P": [b[f"pmiss{j}"][ar, idx] for j in range(3)]}


def crc_index(Lsum, n, alpha):
    """Largest candidate index whose corrected empirical risk (sum+1)/(n+1) is <= alpha."""
    return max(int(np.searchsorted((Lsum / K_NN + 1.0) / (n + 1.0), alpha, side="right")) - 1, 0)


# ---------------------------------------------------------------- online procedures
def run_online(tabs, r0, alpha, A, obs="L", pj=0, a_cap=1.0, mult=False):
    """ACI-style level tracking, vectorised over (kappa, seed). Returns per-state risk and cost.
    mult: multiplicative update a <- a exp((kappa/alpha)(alpha - loss)); equal to the additive one to
    first order at a = alpha, but a single bad audit cannot push a small level below the exact-scan floor."""
    kap = np.repeat(np.array(KAPPAS), N_SEEDS)
    seed = np.tile(np.arange(N_SEEDS), len(KAPPAS))
    nst = len(tabs)
    draws = np.stack([np.random.default_rng([s, 17]).integers(0, tabs[0]["L"].shape[0], (nst, A))
                      for s in range(N_SEEDS)])
    a = np.full(kap.size, alpha, np.float64)
    risk = np.zeros((nst, kap.size))
    cost = np.zeros((nst, kap.size))
    for i, T in enumerate(tabs):
        O = T["L"] if obs == "L" else T["P"][pj]
        n = O.shape[0]
        for t in range(A):
            j = np.maximum(np.searchsorted(r0, a, side="right") - 1, 0)
            risk[i] += T["R"][j]
            cost[i] += T["cost"][j]
            loss = O[draws[seed, i, t] % n, j] / K_NN
            a = np.minimum(a * np.exp(kap / alpha * (alpha - loss)) if mult else a + kap * (alpha - loss), a_cap)
    return (risk / A).reshape(nst, len(KAPPAS), N_SEEDS), (cost / A).reshape(nst, len(KAPPAS), N_SEEDS)


def run_window(tabs, calL, alpha, A, m):
    """Sliding-window conformal risk control on the last m audited queries (starts on the
    calibration set). Returns per-state risk and cost, (n_states, N_SEEDS)."""
    nst = len(tabs)
    risk = np.zeros((nst, N_SEEDS))
    cost = np.zeros((nst, N_SEEDS))
    for s in range(N_SEEDS):
        rng = np.random.default_rng([s, 17])
        draws = rng.integers(0, tabs[0]["L"].shape[0], (nst, A))
        ring = calL[-m:].astype(np.int32).copy()
        S = ring.sum(0)
        ptr = 0
        for i, T in enumerate(tabs):
            n = T["L"].shape[0]
            for t in range(A):
                j = crc_index(S, m, alpha)
                risk[i, s] += T["R"][j]
                cost[i, s] += T["cost"][j]
                row = T["L"][draws[i, t] % n].astype(np.int32)
                S += row - ring[ptr]
                ring[ptr] = row
                ptr = (ptr + 1) % m
    return risk / A, cost / A


def summ(risk, cost):
    """risk, cost: (n_states, n_seeds) -> per-state mean/sd over seeds and per-seed stream means."""
    return {"recall": (1 - risk.mean(1)).tolist(), "recall_sd": risk.std(1).tolist(),
            "cost": cost.mean(1).tolist(),
            "stream_recall_per_seed": (1 - risk[1:].mean(0)).tolist(),
            "stream_cost_per_seed": cost[1:].mean(0).tolist()}


# ---------------------------------------------------------------- one (policy, regime)
def study(d, pol, reg, n_states, grid, diag, alphas):
    z0 = np.load(f"{d}/{pol}_s00.npz")
    nlist, nl0 = int(z0["nlist"]), int(z0["n_live"])
    train, cal = block(z0, f"{reg}_fresh"), block(z0, f"{reg}_cal")
    tune = {k: v[:1000] for k, v in train.items()}
    zs = [np.load(f"{d}/{pol}_s{i:02d}.npz") for i in range(n_states)]
    serve = [block(z, f"{reg}_serve") for z in zs]
    nlive = [int(z["n_live"]) for z in zs]
    out = {"_state": {"size_cv": [float(z["sizes"].std() / z["sizes"].mean()) for z in zs],
                      "n_live": nlive, "rk_censored": [int(z["rk_censored"]) for z in zs],
                      "audit_g": grid[z0["audit_gidx"]].tolist(),
                      "audit_cost": [[float(b["cum"][:, j].mean() + nlist) for j in z0["audit_gidx"]] for b in serve],
                      "audit_recall": [[float(1 - b["miss"][:, j].mean() / K_NN) for j in z0["audit_gidx"]] for b in serve]}}
    learned = fit_learned(train, grid, nl0)
    for alpha in alphas:
        res = {}
        # ConANN-style penalty: grid search on the tuning queries, fewest probes after calibration
        best = None
        for lam, kreg in itertools.product(CONANN_LAM, CONANN_KREG):
            f = make_rule("conann", grid, diag, (lam, kreg))
            U = f(tune, nl0)
            C = candidates(U)
            T = tables(U, tune, C, nlist, grid)
            j = crc_index(T["L"].sum(0), U.shape[0], alpha)
            if best is None or T["probes"][j] < best[0]:
                best = (float(T["probes"][j]), lam, kreg)
        rules = {"fixed": make_rule("fixed", grid, diag), "ratio": make_rule("ratio", grid, diag),
                 "conann": make_rule("conann", grid, diag, best[1:]),
                 "learned": make_rule("learned", grid, diag, learned)}
        for name, f in rules.items():
            t0 = time.perf_counter()
            Ucal = f(cal, nl0)
            C = candidates(Ucal)
            Tcal = tables(Ucal, cal, C, nlist, grid)
            ncal = Ucal.shape[0]
            r0 = (Tcal["L"].sum(0) / K_NN + 1.0) / (ncal + 1.0)
            j0 = crc_index(Tcal["L"].sum(0), ncal, alpha)
            tabs = [tables(f(b, nl), b, C, nlist, grid) for b, nl in zip(serve, nlive)]
            r = {"theta0": float(C[j0]), "n_cand": int(C.size)}
            if name == "conann":
                r["lam"], r["kreg"] = best[1], best[2]
            r["frozen"] = {"recall": [float(1 - T["R"][j0]) for T in tabs],
                           "cost": [float(T["cost"][j0]) for T in tabs],
                           "probes": [float(T["probes"][j0]) for T in tabs]}
            jo = [max(int(np.searchsorted(T["R"], alpha, side="right")) - 1, 0) for T in tabs]
            r["oracle"] = {"recall": [float(1 - T["R"][j]) for T, j in zip(tabs, jo)],
                           "cost": [float(T["cost"][j]) for T, j in zip(tabs, jo)],
                           "probes": [float(T["probes"][j]) for T, j in zip(tabs, jo)]}
            # exchangeable check at state 0: random calibration/test splits of cal + served queries
            pool = np.concatenate([Tcal["L"], tabs[0]["L"]]).astype(np.int64)
            rng = np.random.default_rng(123)
            tr = []
            for _ in range(200):
                perm = rng.permutation(pool.shape[0])
                js = crc_index(pool[perm[:ncal]].sum(0), ncal, alpha)
                tr.append(pool[perm[ncal:], js].mean() / K_NN)
            r["split_check"] = {"mean_test_risk": float(np.mean(tr)), "sd": float(np.std(tr)),
                                "max": float(np.max(tr))}
            r["online"] = {}
            for A in A_LIST:
                risk, cost = run_online(tabs, r0, alpha, A)
                r["online"][str(A)] = {str(k): summ(risk[:, a], cost[:, a]) for a, k in enumerate(KAPPAS)}
            r["online_mult"] = {}
            for A in (100, 300, 1000):
                risk, cost = run_online(tabs, r0, alpha, A, mult=True)
                r["online_mult"][str(A)] = {str(k): summ(risk[:, a], cost[:, a]) for a, k in enumerate(KAPPAS)}
            r["proxy"] = {}
            for pj in range(3):
                risk, cost = run_online(tabs, r0, alpha, 300, obs="P", pj=pj)
                r["proxy"][str(pj)] = {str(k): summ(risk[:, a], cost[:, a]) for a, k in enumerate(KAPPAS)}
            r["window"] = {}
            for A in WIN_A:
                r["window"][str(A)] = {}
                for m in WIN_M:
                    risk, cost = run_window(tabs, Tcal["L"], alpha, A, m)
                    r["window"][str(A)][str(m)] = summ(risk, cost)
            res[name] = r
            print(f"    {pol} {reg} a={alpha} {name:<8} frozen recall s0={r['frozen']['recall'][0]:.4f} "
                  f"min={min(r['frozen']['recall']):.4f} end={r['frozen']['recall'][-1]:.4f} | "
                  f"cost s0={r['frozen']['cost'][0]:.0f} oracle_end={r['oracle']['cost'][-1]:.0f} "
                  f"({time.perf_counter() - t0:.0f}s)", flush=True)
        out[str(alpha)] = res
    # reference: the learned rule retrained on every state's own fresh queries, oracle threshold
    ref = {str(a): {"cost": [], "recall": []} for a in alphas}
    for i in range(n_states):
        fb = block(zs[i], f"{reg}_fresh")
        f = make_rule("learned", grid, diag, fit_learned(fb, grid, nlive[i]))
        U = f(serve[i], nlive[i])
        T = tables(U, serve[i], candidates(f(fb, nlive[i])), nlist, grid)
        for a in alphas:
            j = max(int(np.searchsorted(T["R"], a, side="right")) - 1, 0)
            ref[str(a)]["cost"].append(float(T["cost"][j]))
            ref[str(a)]["recall"].append(float(1 - T["R"][j]))
    out["_retrained_oracle"] = ref
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--nlist", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--policies", default="")
    ap.add_argument("--regimes", default="stat,track")
    ap.add_argument("--alphas", default="0.1,0.05")
    ap.add_argument("--max-states", type=int, default=0)
    a = ap.parse_args()
    d = f"results/v3_prof/{a.dataset}_nl{a.nlist}_seed{a.seed}"
    meta = json.load(open(f"{d}/meta.json"))
    grid = np.array(meta["grid"], np.int64)
    pols = a.policies.split(",") if a.policies else meta["policies"]
    n_states = min(meta["n_states"], a.max_states) if a.max_states else meta["n_states"]
    alphas = [float(x) for x in a.alphas.split(",")]
    os.makedirs("results/v3", exist_ok=True)
    path = f"results/v3/{a.dataset}_nl{a.nlist}_seed{a.seed}.json"
    out = json.load(open(path)) if os.path.exists(path) else {}
    out["_meta"] = {**meta, "n_states_used": n_states, "A_LIST": A_LIST, "KAPPAS": KAPPAS,
                    "WIN_A": WIN_A, "WIN_M": WIN_M, "N_SEEDS": N_SEEDS}
    for pol in pols:
        for reg in a.regimes.split(","):
            t0 = time.perf_counter()
            out[f"{pol}/{reg}"] = study(d, pol, reg, n_states, grid, float(meta["bbox_diag"]), alphas)
            with open(path + ".tmp", "w") as fh:
                json.dump(out, fh, default=float)
            os.replace(path + ".tmp", path)
            print(f"  == {pol}/{reg} done in {time.perf_counter() - t0:.0f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
