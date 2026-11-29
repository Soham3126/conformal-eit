"""Experiment 9: ablation study and statistical tests.

Uses the data and results of Experiments 1-8 (no new simulations):
  * simulated model-error levels  data/conf_level{0..3}.mat, data/conf_tune.mat, data/conf_ops_b3cr.mat,
                                  data/exp6_recon_cache.npz (Gauss-Newton, Tikhonov, TV images)
  * real KTC2023 phantoms         data/ktc/, data/conf_ops_ktc.mat, data/conf_ktc_sim.mat,
                                  results/exp3_ktc_registration.mat
  * real KIT4/KIT5 measurements   results/exp8_kit_figdata.npy, exp8_kit_metrics.csv, exp8_kit_info.json

Every number is computed per phantom (simulations: averaged over the 200 random splits in which the
phantom was a test phantom; KTC2023: leave one out; KIT4/KIT5: thresholds calibrated on simulations,
repeats of one setup averaged, so the unit is the setup).

Analyses
  A. component ablation of the anomaly sets (25% rule; pixel CRC; object CRC; both; + persistence count)
  B. reconstruction dependency (GREIT, Gauss-Newton, Tikhonov, TV) x (25% rule, pixel CRC, topology-aware CRC),
     including the bottleneck distance between the persistence diagram of the image and that of the truth
  C. error-bar ablation (CRC all pixels, grouped, grouped adaptive) on the four simulated levels
  D. statistical tests between methodologies:
       Friedman test with Kendall's W and post-hoc Wilcoxon signed-rank tests (Holm-adjusted),
       paired permutation (sign-flip) tests, bootstrap 95% confidence intervals,
       effect sizes (matched-pairs rank-biserial correlation r, Cohen's d_z)
  E. statistical assessment of the calibration risk: mean realised loss, bootstrap 95% CI and
     one-sided bootstrap p-value for H1: risk > alpha

    python run_stats.py            (about 15 minutes)
Writes results/exp9_ablation_sets.csv, exp9_recon_dependency.csv, exp9_errorbars.csv,
exp9_tests.csv, exp9_friedman.csv, exp9_calibration_risk.csv, exp9_kit_per_setup.csv and fig_stats_risk.png.
"""
import argparse, json, os, sys
import h5py
import numpy as np
import pandas as pd
import scipy.io as sio
from scipy import stats
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.sparse import csr_matrix

from run_seg_metrics import (CAL_FRAC, I25, LGRID, N_SPLITS, SEED, Grid, crc_index, load_ktc, load_ops,
                             rel_score, seg_loss_curves)
from run_topology import Phantoms, thresholds, TAU_GRID
from run_comparison import load_ops_full, load_set
from seg_metrics import region_metrics, boundary_metrics
import topology as tp
from run_kit import KitGrid  # noqa: F401  (needed to unpickle exp8_kit_figdata.npy)

ALPHA = 0.10
N_BOOT = 10000
N_PERM = 20000
RNG = np.random.default_rng(SEED + 900)


# ------------------------------------------------------------------ statistics
def boot_ci(x, n=N_BOOT, level=0.95):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) < 2:
        return (np.nan, np.nan)
    m = x[RNG.integers(0, len(x), (n, len(x)))].mean(1)
    return tuple(np.quantile(m, [(1 - level) / 2, (1 + level) / 2]))


def boot_p_greater(x, alpha, n=N_BOOT):
    """One-sided bootstrap p-value for H0: E[x] <= alpha against H1: E[x] > alpha (shifted null)."""
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) < 2:
        return np.nan
    m = x.mean(); x0 = x - m + alpha
    mb = x0[RNG.integers(0, len(x), (n, len(x)))].mean(1)
    return float((np.sum(mb >= m) + 1) / (n + 1))


def perm_test(d, n=N_PERM):
    """Two-sided paired permutation (sign-flip) test of mean difference = 0."""
    d = np.asarray(d, float); d = d[~np.isnan(d)]
    if len(d) == 0 or np.allclose(d, 0):
        return 1.0
    obs = abs(d.mean())
    signs = RNG.choice([-1.0, 1.0], (n, len(d)))
    return float((np.sum(np.abs((signs * d).mean(1)) >= obs - 1e-12) + 1) / (n + 1))


def wilcoxon(a, b):
    """Two-sided Wilcoxon signed-rank test, matched-pairs rank-biserial r and Cohen's d_z."""
    d = np.asarray(a, float) - np.asarray(b, float); d = d[~np.isnan(d)]
    nz = d[d != 0]
    if len(nz) == 0:
        return 1.0, 0.0, 0.0
    p = stats.wilcoxon(nz, zero_method="wilcox", alternative="two-sided").pvalue if len(nz) > 0 else 1.0
    rk = stats.rankdata(np.abs(nz)); wp, wm = rk[nz > 0].sum(), rk[nz < 0].sum()
    r = (wp - wm) / (wp + wm)
    dz = d.mean() / d.std(ddof=1) if len(d) > 1 and d.std(ddof=1) > 0 else np.nan
    return float(p), float(r), float(dz)


def holm(p):
    p = np.asarray(p, float); out = np.full_like(p, np.nan); ok = ~np.isnan(p)
    q = p[ok]; o = np.argsort(q); m = len(q); adj = np.empty(m); run = 0.0
    for k, i in enumerate(o):
        run = max(run, min(1.0, (m - k) * q[i])); adj[i] = run
    out[ok] = adj
    return out


def friedman(M):
    """M: n x k (rows = phantoms). Returns chi2, p, Kendall's W, mean ranks."""
    M = M[~np.isnan(M).any(1)]
    n, k = M.shape
    ch, p = stats.friedmanchisquare(*M.T)
    W = ch / (n * (k - 1))
    ranks = np.apply_along_axis(lambda r: stats.rankdata(-r), 1, M).mean(0)   # rank 1 = best (highest)
    return float(ch), float(p), float(W), ranks, n


# ------------------------------------------------------------------ persistence distance
def bottleneck(A, B):
    """Bottleneck distance between two persistence diagrams (rows (birth, death)); the diagonal
    is reachable at distance (birth - death) / 2."""
    A = np.asarray(A, float).reshape(-1, 2); B = np.asarray(B, float).reshape(-1, 2)
    n, m = len(A), len(B)
    dA = (A[:, 0] - A[:, 1]) / 2; dB = (B[:, 0] - B[:, 1]) / 2
    C = np.zeros((n + m, n + m))
    C[:n, :m] = np.max(np.abs(A[:, None, :] - B[None, :, :]), 2)
    C[:n, m:] = np.inf; C[np.arange(n), m + np.arange(n)] = dA
    C[n:, :m] = np.inf; C[n + np.arange(m), np.arange(m)] = dB
    C[n:, m:] = 0.0
    cand = np.unique(C[np.isfinite(C)])
    lo, hi = 0, len(cand) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        G = csr_matrix((C <= cand[mid]).astype(int))
        if np.all(maximum_bipartite_matching(G, perm_type="column") >= 0):
            hi = mid
        else:
            lo = mid + 1
    return float(cand[lo])


def truth_diagram(timg):
    n = tp.label(timg)[1]
    return np.tile([1.0, 0.0], (max(n, 0), 1)) if n else np.zeros((0, 2))


# ------------------------------------------------------------------ per-phantom evaluation
class Scorer:
    """Per-phantom metrics of the set {score >= LGRID[k]} (cached)."""

    def __init__(self, P):
        self.P, self.c = P, {}
        self.dx = P.grid.dx if hasattr(P.grid, "dx") else 1.0

    def __call__(self, i, k):
        if (i, k) not in self.c:
            P = self.P; m = P.S[:, i] >= LGRID[k]; t = P.T[:, i].astype(bool)
            r = region_metrics(m, t)
            S = P.img[i] >= LGRID[k]
            bf = boundary_metrics(S, P.tim[i], self.dx)["boundary_f1"]
            ts = tp.topo_scores(S, P.tim[i])
            self.c[(i, k)] = dict(dice=r["dice"], iou=r["iou"], boundary_f1=bf,
                                  pix_spurious=P.Lin[i, k], pix_missed=P.Lout[i, k], obj_missed=P.Lobj[i, k],
                                  comp_spurious=P.Lcomp[i, k], area=m.sum() / max(t.sum(), 1),
                                  beta0_err=ts["betti0_err"], count_exact=ts["count_exact"])
        return self.c[(i, k)]


SETNAMES = ["inner_pix", "outer_pix", "inner_top", "outer_top", "inner_both", "outer_both"]


def crossfit(P, splits, alpha=ALPHA):
    """Per-phantom metrics of every conformal set (averaged over the splits where the phantom is
    a test phantom), of the 25% set, and of the persistence count."""
    sc = Scorer(P); N = P.N
    acc = {m: [[] for _ in range(N)] for m in SETNAMES}
    true_n = np.array([tp.label(t)[1] for t in P.tim])
    cnt = np.array([[tp.persistent_count(pr, t) for t in TAU_GRID] for pr in P.pairs])
    err = np.abs(cnt - true_n[:, None]); cexact = [[] for _ in range(N)]
    for cal, tst in splits:
        th = thresholds(P, cal, alpha)
        j = int(np.argmin(err[cal].mean(0)))
        for i in tst:
            for m in SETNAMES:
                acc[m][i].append(sc(i, th[m]))
            cexact[i].append(float(err[i, j] == 0))
    out = {}
    for m in SETNAMES:
        out[m] = pd.DataFrame([{k: np.mean([d[k] for d in acc[m][i]]) for k in acc[m][i][0]} for i in range(N)])
    out["greit25"] = pd.DataFrame([sc(i, I25) for i in range(N)])
    out["count"] = np.array([np.mean(c) for c in cexact])
    out["bottleneck"] = np.array([bottleneck(P.pairs[i], truth_diagram(P.tim[i])) for i in range(N)])
    return out


# ------------------------------------------------------------------ data
def sim_level(root, lv):
    data = os.path.join(root, "conformal_eit", "data")
    R, C, dx = load_ops(os.path.join(data, "conf_ops_b3cr.mat"))
    D = load_set(os.path.join(data, f"conf_level{lv}.mat"))
    return R, Grid(C, dx), D


def sim_splits(n, L):
    rng = np.random.default_rng(SEED + L); nc = int(round(CAL_FRAC * n))
    return [(p[:nc], p[nc:]) for p in (rng.permutation(n) for _ in range(N_SPLITS))]


def loo_splits(n):
    return [(np.array([i for i in range(n) if i != j]), np.array([j])) for j in range(n)]


# ------------------------------------------------------------------ A + B: sets
def analyse_sets(root, res):
    data = os.path.join(root, "conformal_eit", "data")
    cache = np.load(os.path.join(data, "exp6_recon_cache.npz"))
    per = {}                                          # (dataset, recon) -> crossfit output
    R, grid, D = sim_level(root, 3)
    imgs = {"GREIT": R @ D["Y"], "Gauss-Newton": cache["sim_level3_gn"], "Tikhonov": cache["sim_level3_tikhonov"],
            "TV": cache["sim_level3_tv"]}
    spl = sim_splits(D["Y"].shape[1], 4)
    for nm, X in imgs.items():
        print(f"   simulations level 3, {nm} ...", flush=True)
        per[("sim", nm)] = crossfit(Phantoms(rel_score(X), D["T"], grid), spl)
    K = load_ktc(root)
    imgs = {"GREIT": K["X"], "Gauss-Newton": cache["ktc_real_gn"], "Tikhonov": cache["ktc_real_tikhonov"],
            "TV": cache["ktc_real_tv"]}
    for nm, X in imgs.items():
        print(f"   KTC2023, {nm} ...", flush=True)
        per[("ktc", nm)] = crossfit(Phantoms(rel_score(X), K["T"], K["grid"]), loo_splits(K["T"].shape[1]))
    return per, K


def kit_sets(root):
    """Per-setup metrics of the KIT4/KIT5 sets, thresholds calibrated on simulations."""
    res = os.path.join(root, "conformal_eit", "results")
    figs = np.load(os.path.join(res, "exp8_kit_figdata.npy"), allow_pickle=True).item()
    info = json.load(open(os.path.join(res, "exp8_kit_info.json")))
    rows = []
    for tank, F in figs.items():
        g = F["grid"]; Sr, Tr = F["Sr"], F["Tr"]
        P = type("P", (), {})()
        P.S, P.T, P.grid, P.N = Sr, Tr, g, Sr.shape[1]
        P.img = [g.image(Sr[:, j], fill=0.0) for j in range(P.N)]
        P.tim = [g.image(Tr[:, j], fill=False).astype(bool) for j in range(P.N)]
        P.Lin, P.Lout = seg_loss_curves(Sr, Tr)
        P.Lobj = np.zeros_like(P.Lin); P.Lcomp = np.zeros_like(P.Lin)
        for j in range(P.N):
            tl, nt = tp.label(P.tim[j])
            pk = np.array([P.img[j][tl == q].max() for q in range(1, nt + 1)])
            P.Lobj[j] = (pk[None, :] < LGRID[:, None]).mean(1) if nt else 0.0
            for k in np.unique([v for d in F["thr"].values() for v in d.values()] + [I25]):
                S = P.img[j] >= LGRID[k]; sl, ns = tp.label(S)
                P.Lcomp[j, k] = (sum(1 for c in range(1, ns + 1) if not P.tim[j][sl == c].any()) / ns) if ns else 0.0
        P.pairs = [tp.persistence0(P.img[j], g.tank) for j in range(P.N)]
        sc = Scorer(P); sc.dx = np.sqrt(g.dxx * g.dxy)
        th = F["thr"][ALPHA]; tau = info[tank]["count_tau"]
        for j, f in enumerate(F["files"]):
            r = dict(tank=tank, file=f, setup=setup_of(f))
            for m in ["greit25"] + SETNAMES:
                d = sc(j, I25 if m == "greit25" else th[m])
                r.update({f"{m}:{k}": v for k, v in d.items()})
            r["count:count_exact"] = float(tp.persistent_count(P.pairs[j], tau) == tp.label(P.tim[j])[1])
            r["bottleneck"] = bottleneck(P.pairs[j], truth_diagram(P.tim[j]))
            rows.append(r)
    df = pd.DataFrame(rows)
    return df.groupby(["tank", "setup"], sort=False).mean(numeric_only=True).reset_index()


def setup_of(f):
    import re
    b = os.path.basename(f).replace(".mat", "")
    return re.sub(r"_\d+$", "", b)


# ------------------------------------------------------------------ C: error bars
def exact_lambda(Rn, G, alpha):
    """Exact CRC multiplier for grouped interval miscoverage (port of crc_interval_lambda.m)."""
    n = Rn.shape[1]; t = (alpha * (n + 1) - 1) / n
    W = G / np.maximum(G.sum(0, keepdims=True), 1) / n
    r, w = Rn[G], W[G]
    if t < 0:
        return np.inf
    o = np.argsort(-r); cs = np.cumsum(w[o])
    idx = np.searchsorted(cs, t, side="right")
    return float(r[o][idx]) if idx < len(r) else 0.0


def analyse_errorbars(root):
    data = os.path.join(root, "conformal_eit", "data")
    R, C, dx = load_ops(os.path.join(data, "conf_ops_b3cr.mat"))
    Dt = load_set(os.path.join(data, "conf_tune.mat")); Gt = R @ Dt["Y"]
    a_g = float(Gt.ravel() @ Dt["XT"].ravel() / (Gt.ravel() @ Gt.ravel()))
    out = {}
    for lv in range(4):
        D = load_set(os.path.join(data, f"conf_level{lv}.mat"))
        X = a_g * (R @ D["Y"]); XT, T = D["XT"], D["T"]; n = X.shape[1]
        E = np.abs(XT - X); A = np.abs(X) >= 0.25 * np.abs(X).max(0, keepdims=True)
        rng = np.random.default_rng(SEED + 100 + lv + 1); nc = int(round(CAL_FRAC * n))
        acc = {m: [[] for _ in range(n)] for m in ("all", "grouped", "adaptive")}
        for _ in range(N_SPLITS):
            p = rng.permutation(n); cal, tst = p[:nc], p[nc:]
            h = len(cal) // 2; cf, cc = cal[:h], cal[h:]
            e_, x_ = E[:, cf][A[:, cf]], np.abs(X[:, cf])[A[:, cf]]
            c1, c0 = np.polyfit(x_, e_, 1); c0 = max(c0, 1e-3 * e_.mean()); c1 = max(c1, 0.0)
            U = c0 + c1 * np.abs(X)
            l_all = exact_lambda(E[:, cal], np.ones_like(A[:, cal]), ALPHA)
            lg = (exact_lambda(E[:, cal], A[:, cal], ALPHA), exact_lambda(E[:, cal], ~A[:, cal], ALPHA))
            la = (exact_lambda(E[:, cc] / U[:, cc], A[:, cc], ALPHA), exact_lambda(E[:, cc] / U[:, cc], ~A[:, cc], ALPHA))
            for i in tst:
                a, t = A[:, i], T[:, i]
                for m, hw in (("all", np.full(len(a), l_all)), ("grouped", np.where(a, lg[0], lg[1])),
                              ("adaptive", np.where(a, la[0], la[1]) * U[:, i])):
                    miss = E[:, i] > hw
                    acc[m][i].append([miss[a].mean() if a.any() else np.nan, miss[~a].mean() if (~a).any() else np.nan,
                                      miss[t].mean() if t.any() else np.nan, 2 * hw[a].mean() if a.any() else np.nan])
        out[lv] = {m: np.array([np.nanmean(v, 0) for v in acc[m]]) for m in acc}
        print(f"   error bars, level {lv}: GREIT scale {a_g:.4g}", flush=True)
    return out


# ------------------------------------------------------------------ E: calibration risk
def analyse_risk(root, per, K, kit):
    rows = []
    def add(ds, cal, setname, loss, x, alpha=ALPHA):
        lo, hi = boot_ci(x)
        rows.append(dict(dataset=ds, calibration=cal, set=setname, loss=loss, alpha=alpha, n=int(np.sum(~np.isnan(x))),
                         mean=float(np.nanmean(x)), ci_lo=lo, ci_hi=hi, p_exceed=boot_p_greater(x, alpha)))
    g = per[("sim", "GREIT")]
    add("Simulations, level 3", "simulations", "inner", "spurious area", g["inner_both"]["pix_spurious"].values)
    add("Simulations, level 3", "simulations", "outer", "missed area", g["outer_both"]["pix_missed"].values)
    add("Simulations, level 3", "simulations", "outer", "missed objects", g["outer_both"]["obj_missed"].values)
    add("Simulations, level 3", "simulations", "inner", "spurious components", g["inner_both"]["comp_spurious"].values)
    g = per[("ktc", "GREIT")]
    add("KTC2023 real", "real (LOO)", "inner", "spurious area", g["inner_both"]["pix_spurious"].values)
    add("KTC2023 real", "real (LOO)", "outer", "missed area", g["outer_both"]["pix_missed"].values)
    add("KTC2023 real", "real (LOO)", "outer", "missed objects", g["outer_both"]["obj_missed"].values)
    add("KTC2023 real", "real (LOO)", "inner", "spurious components", g["inner_both"]["comp_spurious"].values)
    # KTC2023 calibrated on simulations of the KTC tank (as in table 3), alpha = 0.10 and 0.20
    data = os.path.join(root, "conformal_eit", "data")
    Rk, _, _ = load_ops(os.path.join(data, "conf_ops_ktc.mat"))
    ks = load_set(os.path.join(data, "conf_ktc_sim.mat"))
    Lis, Los = seg_loss_curves(rel_score(Rk @ ks["Y"]), ks["T"])
    Lir, Lor = seg_loss_curves(rel_score(K["X"]), K["T"])
    for a in (0.10, 0.20):
        add("KTC2023 real", "simulations", "inner", "spurious area", Lir[:, crc_index(Lis, a, "nonincreasing")], a)
        add("KTC2023 real", "simulations", "outer", "missed area", Lor[:, crc_index(Los, a, "nondecreasing")], a)
        nr = Lir.shape[0]
        li = np.array([Lir[j, crc_index(np.delete(Lir, j, 0), a, "nonincreasing")] for j in range(nr)])
        lo_ = np.array([Lor[j, crc_index(np.delete(Lor, j, 0), a, "nondecreasing")] for j in range(nr)])
        if a == 0.20:
            add("KTC2023 real", "real (LOO)", "inner", "spurious area", li, a)
            add("KTC2023 real", "real (LOO)", "outer", "missed area", lo_, a)
    # KIT4/KIT5, per setup (sim-calibrated thresholds), and leave-one-setup-out on the real data
    res = os.path.join(root, "conformal_eit", "results")
    rc = pd.read_csv(os.path.join(res, "exp8_kit_realcal.csv"))
    for grp, tanks in (("KIT4 agar", ["cyl", "chest"]), ("KIT5 head", ["head"])):
        s = kit[kit.tank.isin(tanks)]
        add(grp + " real", "simulations", "inner", "spurious area", s["inner_both:pix_spurious"].values)
        add(grp + " real", "simulations", "outer", "missed area", s["outer_both:pix_missed"].values)
        add(grp + " real", "simulations", "outer", "missed objects", s["outer_both:obj_missed"].values)
        add(grp + " real", "simulations", "inner", "spurious components", s["inner_both:comp_spurious"].values)
    loso = kit_loso(root)
    for (tank, a), d in loso.items():
        add(f"KIT5 head real" if tank == "head" else "KIT4 chest real", "real (LOSO)", "inner", "spurious area", d[0], a)
        add(f"KIT5 head real" if tank == "head" else "KIT4 chest real", "real (LOSO)", "outer", "missed area", d[1], a)
    return pd.DataFrame(rows)


def kit_loso(root):
    """Per-setup losses of the leave-one-setup-out calibration (as in exp8_kit_realcal.csv)."""
    res = os.path.join(root, "conformal_eit", "results")
    figs = np.load(os.path.join(res, "exp8_kit_figdata.npy"), allow_pickle=True).item()
    out = {}
    for tank in ("chest", "head"):
        F = figs[tank]; Lir, Lor = seg_loss_curves(F["Sr"], F["Tr"])
        st = np.array([setup_of(f) for f in F["files"]]); us = list(dict.fromkeys(st))
        for a in (0.10, 0.20):
            ri, ro = np.zeros(len(st)), np.zeros(len(st))
            for u in us:
                h = st == u
                ri[h] = Lir[h, crc_index(Lir[~h], a, "nonincreasing")]
                ro[h] = Lor[h, crc_index(Lor[~h], a, "nondecreasing")]
            out[(tank, a)] = (np.array([ri[st == u].mean() for u in us]), np.array([ro[st == u].mean() for u in us]))
    return out


# ------------------------------------------------------------------ D: tests between methodologies
METHODS6 = [("GREIT 25%", "greit25"), ("Conformal inner", "inner_both"), ("Conformal outer", "outer_both")]


def compare_methods(per, kit, root):
    """Friedman over the six methods of table 5 and post-hoc tests of the conformal sets against the others."""
    res = os.path.join(root, "conformal_eit", "results")
    met = pd.read_csv(os.path.join(res, "exp8_kit_metrics.csv"))
    met["setup"] = met.file.map(setup_of)
    names = ["GREIT 25%", "Conformal inner", "Conformal outer", "Gauss-Newton 25%", "Tikhonov 25%", "TV 25%"]
    datasets = {}
    for ds in ("sim", "ktc"):
        cols = {}
        for nm, key in METHODS6:
            cols[nm] = per[(ds, "GREIT")][key]
        for nm in ("Gauss-Newton", "Tikhonov", "TV"):
            cols[nm + " 25%"] = per[(ds, nm)]["greit25"]
        datasets["Simulations, level 3" if ds == "sim" else "KTC2023 real"] = cols
    for grp, tanks in (("KIT4 agar real", ["cyl", "chest"]), ("KIT5 head real", ["head"])):
        m = met[met.tank.isin(tanks)].groupby(["setup", "method"]).mean(numeric_only=True).reset_index()
        cols = {nm: m[m.method == nm].set_index("setup").rename(columns={"boundary_f1": "boundary_f1"}) for nm in names}
        datasets[grp] = cols
    fr, tests = [], []
    for ds, cols in datasets.items():
        for metric in ("dice", "iou", "boundary_f1"):
            M = np.column_stack([np.asarray(cols[nm][metric], float) for nm in names])
            if M.shape[0] >= 3:
                ch, p, W, ranks, n = friedman(M)
                fr.append(dict(dataset=ds, metric=metric, n=n, chi2=ch, p=p, kendall_W=W,
                               **{f"rank:{nm}": r for nm, r in zip(names, ranks)}))
            fam = []
            for ref in ("Conformal outer", "Conformal inner"):
                for other in names:
                    if other in ("Conformal outer", "Conformal inner") and other <= ref:
                        continue
                    if other == ref:
                        continue
                    a = np.asarray(cols[ref][metric], float); b = np.asarray(cols[other][metric], float)
                    d = a - b; lo, hi = boot_ci(d)
                    pw, r, dz = wilcoxon(a, b)
                    fam.append(dict(dataset=ds, metric=metric, comparison=f"{ref} vs {other}", n=len(d),
                                    mean_a=np.nanmean(a), mean_b=np.nanmean(b), mean_diff=np.nanmean(d),
                                    ci_lo=lo, ci_hi=hi, p_wilcoxon=pw, p_perm=perm_test(d), r_rb=r, d_z=dz))
            ph = holm([f["p_wilcoxon"] for f in fam]); pp = holm([f["p_perm"] for f in fam])
            for f, a_, b_ in zip(fam, ph, pp):
                f["p_wilcoxon_holm"], f["p_perm_holm"] = a_, b_
            tests += fam
    return pd.DataFrame(fr), pd.DataFrame(tests)


def ablation_tests(per, kit):
    """Paired tests of the ablation steps (Holm-adjusted within each dataset)."""
    rows = []
    specs = [("A2 pixel CRC vs A1 25% rule", "outer_pix", "greit25", "dice"),
             ("A4 pixel+object vs A2 pixel CRC", "outer_both", "outer_pix", "dice"),
             ("A4 pixel+object vs A2 pixel CRC", "outer_both", "outer_pix", "obj_missed"),
             ("A4 pixel+object vs A2 pixel CRC", "inner_both", "inner_pix", "comp_spurious"),
             ("A4 pixel+object vs A3 object CRC", "outer_both", "outer_top", "pix_missed"),
             ("A4 pixel+object vs A3 object CRC", "inner_both", "inner_top", "pix_spurious")]
    sources = {"Simulations, level 3": per[("sim", "GREIT")], "KTC2023 real": per[("ktc", "GREIT")]}
    for ds, g in sources.items():
        fam = []
        for name, a_, b_, metric in specs:
            a, b = g[a_][metric].values, g[b_][metric].values
            d = a - b; lo, hi = boot_ci(d); pw, r, dz = wilcoxon(a, b)
            fam.append(dict(dataset=ds, comparison=name, metric=metric, n=len(d), mean_a=a.mean(), mean_b=b.mean(),
                            mean_diff=d.mean(), ci_lo=lo, ci_hi=hi, p_wilcoxon=pw, p_perm=perm_test(d), r_rb=r, d_z=dz))
        # persistence count vs beta0 of the outer set
        a = g["count"]; b = g["outer_both"]["count_exact"].values; d = a - b; lo, hi = boot_ci(d); pw, r, dz = wilcoxon(a, b)
        fam.append(dict(dataset=ds, comparison="A5 persistence count vs A4 outer-set beta0", metric="count_exact", n=len(d),
                        mean_a=a.mean(), mean_b=b.mean(), mean_diff=d.mean(), ci_lo=lo, ci_hi=hi, p_wilcoxon=pw,
                        p_perm=perm_test(d), r_rb=r, d_z=dz))
        ph = holm([f["p_wilcoxon"] for f in fam]); pp = holm([f["p_perm"] for f in fam])
        for f, x, y in zip(fam, ph, pp):
            f["p_wilcoxon_holm"], f["p_perm_holm"] = x, y
        rows += fam
    return pd.DataFrame(rows)


def recon_tests(per):
    """Friedman over the four reconstructions for each set rule, with post-hoc Wilcoxon (Holm)."""
    recs = ["GREIT", "Gauss-Newton", "Tikhonov", "TV"]
    fr, tests = [], []
    for ds, dsn in (("sim", "Simulations, level 3"), ("ktc", "KTC2023 real")):
        for rule, key, metric in (("25% rule", "greit25", "dice"), ("pixel CRC (outer)", "outer_pix", "dice"),
                                  ("topology-aware CRC (outer)", "outer_both", "dice"),
                                  ("pixel CRC (inner)", "inner_pix", "pix_spurious"),
                                  ("pixel CRC (outer)", "outer_pix", "pix_missed")):
            M = np.column_stack([per[(ds, r)][key][metric].values for r in recs])
            ch, p, W, ranks, n = friedman(M if metric == "dice" else -M)
            fr.append(dict(dataset=dsn, rule=rule, metric=metric, n=n, chi2=ch, p=p, kendall_W=W,
                           **{f"rank:{r}": v for r, v in zip(recs, ranks)}))
            if metric == "dice":
                fam = []
                for i in range(4):
                    for j in range(i + 1, 4):
                        a, b = M[:, i], M[:, j]; pw, r_, dz = wilcoxon(a, b)
                        fam.append(dict(dataset=dsn, rule=rule, metric=metric, comparison=f"{recs[i]} vs {recs[j]}",
                                        mean_diff=np.mean(a - b), p_wilcoxon=pw, r_rb=r_, d_z=dz))
                for f, h in zip(fam, holm([f["p_wilcoxon"] for f in fam])):
                    f["p_wilcoxon_holm"] = h
                tests += fam
    # bottleneck distance of the images
    M = {ds: np.column_stack([per[(ds, r)]["bottleneck"] for r in recs]) for ds in ("sim", "ktc")}
    for ds, dsn in (("sim", "Simulations, level 3"), ("ktc", "KTC2023 real")):
        ch, p, W, ranks, n = friedman(-M[ds])
        fr.append(dict(dataset=dsn, rule="image", metric="bottleneck", n=n, chi2=ch, p=p, kendall_W=W,
                       **{f"rank:{r}": v for r, v in zip(recs, ranks)}))
    return pd.DataFrame(fr), pd.DataFrame(tests)


# ------------------------------------------------------------------ tables
def summarise(per, kit, eb):
    abl, rec = [], []
    for ds, dsn in (("sim", "Simulations, level 3"), ("ktc", "KTC2023 real")):
        g = per[(ds, "GREIT")]
        for row, (ki, ko) in (("A1 25% rule", ("greit25", "greit25")), ("A2 pixel CRC", ("inner_pix", "outer_pix")),
                              ("A3 object CRC", ("inner_top", "outer_top")), ("A4 pixel + object CRC", ("inner_both", "outer_both"))):
            abl.append(dict(dataset=dsn, row=row, inner_spurious=g[ki]["pix_spurious"].mean(),
                            inner_comp_spurious=g[ki]["comp_spurious"].mean(), inner_dice=g[ki]["dice"].mean(),
                            outer_missed=g[ko]["pix_missed"].mean(), outer_obj_missed=g[ko]["obj_missed"].mean(),
                            outer_dice=g[ko]["dice"].mean(), outer_beta0_err=g[ko]["beta0_err"].mean(),
                            count_exact=g[ko]["count_exact"].mean()))
        abl.append(dict(dataset=dsn, row="A5 A4 + persistence count", count_exact=float(np.mean(g["count"]))))
        for r in ("GREIT", "Gauss-Newton", "Tikhonov", "TV"):
            p = per[(ds, r)]
            for rule, ki, ko in (("25% rule", "greit25", "greit25"), ("pixel CRC", "inner_pix", "outer_pix"),
                                 ("topology-aware CRC", "inner_both", "outer_both")):
                rec.append(dict(dataset=dsn, reconstruction=r, rule=rule, dice=p[ko]["dice"].mean(), iou=p[ko]["iou"].mean(),
                                boundary_f1=p[ko]["boundary_f1"].mean(), spurious=p[ki]["pix_spurious"].mean(),
                                missed=p[ko]["pix_missed"].mean(),
                                band=(p[ko]["area"] - p[ki]["area"]).mean() if rule != "25% rule" else np.nan,
                                bottleneck=float(np.mean(p["bottleneck"]))))
    for grp, tanks in (("KIT4 agar real", ["cyl", "chest"]), ("KIT5 head real", ["head"])):
        s = kit[kit.tank.isin(tanks)]
        for row, (ki, ko) in (("A1 25% rule", ("greit25", "greit25")), ("A2 pixel CRC", ("inner_pix", "outer_pix")),
                              ("A3 object CRC", ("inner_top", "outer_top")), ("A4 pixel + object CRC", ("inner_both", "outer_both"))):
            abl.append(dict(dataset=grp, row=row, inner_spurious=s[f"{ki}:pix_spurious"].mean(),
                            inner_comp_spurious=s[f"{ki}:comp_spurious"].mean(), inner_dice=s[f"{ki}:dice"].mean(),
                            outer_missed=s[f"{ko}:pix_missed"].mean(), outer_obj_missed=s[f"{ko}:obj_missed"].mean(),
                            outer_dice=s[f"{ko}:dice"].mean(), outer_beta0_err=s[f"{ko}:beta0_err"].mean(),
                            count_exact=s[f"{ko}:count_exact"].mean()))
        abl.append(dict(dataset=grp, row="A5 A4 + persistence count", count_exact=s["count:count_exact"].mean()))
    ebrows, ebtests = [], []
    for lv, d in eb.items():
        r = dict(level=lv)
        for m in d:
            r.update({f"{m}:active": np.nanmean(d[m][:, 0]), f"{m}:background": np.nanmean(d[m][:, 1]),
                      f"{m}:true": np.nanmean(d[m][:, 2]), f"{m}:width": np.nanmean(d[m][:, 3])})
        wa, wg = d["adaptive"][:, 3], d["grouped"][:, 3]
        pw, rr, dz = wilcoxon(wa, wg); lo, hi = boot_ci(1 - wa / wg)
        r.update(width_reduction=1 - np.nanmean(wa) / np.nanmean(wg), red_ci_lo=lo, red_ci_hi=hi, p_wilcoxon=pw,
                 p_perm=perm_test(wa - wg), r_rb=rr, d_z=dz)
        ebrows.append(r)
    eb_df = pd.DataFrame(ebrows); eb_df["p_wilcoxon_holm"] = holm(eb_df.p_wilcoxon)
    return pd.DataFrame(abl), pd.DataFrame(rec), eb_df


def risk_figure(risk, out):
    """Forest plot of the realised calibration risks with bootstrap 95% CIs (fig_stats_risk.png)."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    r = risk.reset_index(drop=True)
    col = {"simulations": "#b2182b", "real (LOO)": "#2166ac", "real (LOSO)": "#1b7837"}
    fig, ax = plt.subplots(figsize=(7.6, 0.24 * len(r) + 1.2))
    y = np.arange(len(r))[::-1]
    for yi, (_, q) in zip(y, r.iterrows()):
        c = col.get(q.calibration, "k")
        ax.plot([q.ci_lo, q.ci_hi], [yi, yi], color=c, lw=1.6)
        ax.plot(q["mean"], yi, "o", color=c, ms=4)
        ax.plot([q.alpha, q.alpha], [yi - 0.4, yi + 0.4], color="k", lw=1.0)
        if q.p_exceed < 0.05:
            ax.text(max(q.ci_hi, q.alpha) + 0.01, yi, "*", va="center", fontsize=9)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{q.dataset}, {q.set} set, {q.loss} (\u03b1={q.alpha:.2f})" for _, q in r.iterrows()], fontsize=6.5)
    ax.set_xlabel("realised loss (mean and bootstrap 95% CI); black tick: target \u03b1", fontsize=8)
    ax.set_xlim(-0.01, 0.65); ax.tick_params(axis="x", labelsize=7); ax.grid(axis="x", alpha=0.3)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=v, marker="o", ms=4, label=f"calibrated on {k}") for k, v in col.items()],
              fontsize=7, loc="lower right", frameon=True)
    fig.tight_layout(); fn = os.path.join(out, "fig_stats_risk.png"); fig.savefig(fn, dpi=250, facecolor="w")
    print("saved", fn)


def main():
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap.add_argument("--root", default=here, help="folder that contains conformal_eit/")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(a.root, "conformal_eit", "results"); os.makedirs(out, exist_ok=True)
    print("== Experiment 9: ablation study and statistical tests ==")
    per, K = analyse_sets(a.root, out)
    print("   KIT4/KIT5 ...", flush=True)
    kit = kit_sets(a.root)
    eb = analyse_errorbars(a.root)
    abl, rec, ebdf = summarise(per, kit, eb)
    fr, tests = compare_methods(per, kit, a.root)
    abt = ablation_tests(per, kit)
    rfr, rtests = recon_tests(per)
    risk = analyse_risk(a.root, per, K, kit)
    files = {"exp9_ablation_sets.csv": abl, "exp9_ablation_tests.csv": abt, "exp9_recon_dependency.csv": rec,
             "exp9_recon_friedman.csv": rfr, "exp9_recon_tests.csv": rtests, "exp9_errorbars.csv": ebdf,
             "exp9_friedman.csv": fr, "exp9_tests.csv": tests, "exp9_calibration_risk.csv": risk,
             "exp9_kit_per_setup.csv": kit}
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    for fn, df in files.items():
        df.to_csv(os.path.join(out, fn), index=False)
        print(f"\n--- {fn} ---\n" + df.round(4).to_string())
    risk_figure(risk, out)
    np.save(os.path.join(out, "exp9_per_phantom.npy"),
            {f"{k[0]}|{k[1]}": {m: (v.to_dict("list") if isinstance(v, pd.DataFrame) else v) for m, v in d.items()}
             for k, d in per.items()}, allow_pickle=True)


if __name__ == "__main__":
    main()
