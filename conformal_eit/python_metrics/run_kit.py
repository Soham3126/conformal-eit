"""Experiment 8: the conformal pipeline on the KIT4/KIT5 phantoms of Hamilton et al.
(Zenodo 10.5281/zenodo.24120439): an agar cylinder and an agar chest-shaped tank
(KIT4, 16 electrodes) and a head-shaped tank with and without a resistive skull
(KIT5, 32 electrodes).

Inputs (from exp8_kit_real.m and make_kit_phantoms.py / kit_photo_gt.py):
  data/kit_<tank>.mat            operators, real data in model units, noise-free simulated data
  data/kit_phantoms_<tank>.csv   parameters of the simulated phantoms
  data/kit_gt/<photo>.npz        ground-truth outlines from the photographs
For each tank the method is calibrated on the simulated phantoms (noise added
here, with the s.d. estimated from repeated water measurements) and tested on
every real measurement:
  * inner/outer anomaly sets (pixel losses) and their topology-aware versions,
  * the 25% rule of GREIT, Gauss-Newton, Tikhonov and TV,
  * grouped adaptive conformal error bars against Bayesian credible intervals
    (the true relative conductivity change of every target is known),
  * standard segmentation and topological scores.
Outputs: results/exp8_kit_*.csv and results/fig_kit_examples.png
"""
import argparse, os, sys, json
import numpy as np
import scipy.io as sio
from matplotlib.path import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_seg_metrics import LGRID, crc_index, seg_loss_curves, rel_score, I25          # noqa: E402
from seg_metrics import region_metrics, boundary_metrics, ssim_metric                    # noqa: E402
from run_comparison import tune_linear, tv_recon, tune_tv                               # noqa: E402
import topology as tp                                                                   # noqa: E402

TANKS = ["cyl", "chest", "head"]
TANK_NAMES = {"cyl": "Agar cylinder", "chest": "Agar chest", "head": "Head"}
ALPHAS = (0.05, 0.10, 0.20)
N_SPLITS = 200
SEED = 2026 + 900
HEAD_REL = (4.70 - 4.00) / 4.00                      # relative change of the head target


# ------------------------------------------------------------------ geometry
class KitGrid:
    """Places the P tank pixels on a rectangular image (for topology and plots)."""

    def __init__(self, C):
        ux = np.unique(np.round(C[:, 0], 9)); uy = np.unique(np.round(C[:, 1], 9))
        self.dxx = np.min(np.diff(ux)); self.dxy = np.min(np.diff(uy))
        self.ix = np.round((C[:, 0] - C[:, 0].min()) / self.dxx).astype(int)
        self.iy = np.round((C[:, 1] - C[:, 1].min()) / self.dxy).astype(int)
        assert len(set(zip(self.ix, self.iy))) == len(C), "pixel grid is not one-to-one"
        self.shape = (self.iy.max() + 1, self.ix.max() + 1)
        self.tank = np.zeros(self.shape, bool); self.tank[self.iy, self.ix] = True
        self.extent = [C[:, 0].min() - self.dxx / 2, C[:, 0].max() + self.dxx / 2,
                       C[:, 1].min() - self.dxy / 2, C[:, 1].max() + self.dxy / 2]

    def image(self, v, fill=0):
        img = np.full(self.shape, fill, dtype=np.result_type(np.asarray(v).dtype, type(fill)))
        img[self.iy, self.ix] = v
        return img


def sim_truth(tank, params, C):
    """Pixel truth (relative change) of the simulated phantoms; one column per phantom."""
    ids = np.unique(params[:, 0])
    X = np.zeros((len(C), len(ids)))
    for j, i in enumerate(ids):
        for t in params[params[:, 0] == i, 1:]:
            if tank == "head":
                X[np.sum((C - t[:2]) ** 2, 1) <= t[2] ** 2, j] = t[3]
            else:
                d = C - t[:2]; th = t[4]
                u = d[:, 0] * np.cos(th) + d[:, 1] * np.sin(th); v = -d[:, 0] * np.sin(th) + d[:, 1] * np.cos(th)
                X[(u / t[2]) ** 2 + (v / t[3]) ** 2 <= 1, j] = t[5]
    return X


# ------------------------------------------------------------------ real ground truth
def photo_name(f):
    """measurement file -> photo stem (repeats share one photo)."""
    s = f[:-4]
    if s[-2] == "_" and s[-1] in "12":
        s = s[:-2]
    return s


def real_truth(tank, files, C, gt_dir, flip):
    """flip = (fx, fy, swap): orientation of the photo relative to the model, chosen in register()."""
    X = np.zeros((len(C), len(files)))
    for j, f in enumerate(files):
        g = np.load(os.path.join(gt_dir, photo_name(f) + ".npz"), allow_pickle=True)
        for poly, rel in zip(g["polys"], g["rel"]):
            p = orient(np.asarray(poly, float), flip)
            if tank == "head":                   # disk of nominal radius around the photo centre
                X[np.sum((C - p[0]) ** 2, 1) <= p[1, 0] ** 2, j] = rel
            else:
                X[Path(p).contains_points(C), j] = rel
    return X


def orient(p, flip):
    fx, fy, sw = flip
    q = p.copy()
    if p.shape[0] == 2 and p[1, 1] == -1:        # head: [centre; radius,-1]
        c = q[0].copy()
        if sw: c = c[::-1]
        c = c * np.array([-1 if fx else 1, -1 if fy else 1])
        return np.vstack([c, q[1]])
    if sw: q = q[:, ::-1]
    return q * np.array([-1 if fx else 1, -1 if fy else 1])


def register(tank, files, C, gt_dir, S, options):
    """Pick the photo orientation with the highest mean Dice against the GREIT 25% sets
    (as for KTC2023); returns the orientation and the Dice of every option."""
    scores = {}
    for fl in options:
        X = real_truth(tank, files, C, gt_dir, fl)
        d = [2 * np.sum((S[:, j] >= 0.25) & (X[:, j] != 0)) / max(np.sum(S[:, j] >= 0.25) + np.sum(X[:, j] != 0), 1)
             for j in range(len(files))]
        scores[fl] = float(np.mean(d))
    best = max(scores, key=scores.get)
    return best, scores


# ------------------------------------------------------------------ evaluation helpers
def set_losses(mask, t):
    nt = max(t.sum(), 1)
    return min((mask & ~t).sum() / nt, 1.0), (~mask & t).sum() / nt, mask.sum() / nt


def obj_curves(img, tim):
    tl, nt = tp.label(tim)
    peaks = np.array([img[tl == j].max() for j in range(1, nt + 1)])
    Lobj = (peaks[None, :] < LGRID[:, None]).mean(1) if nt else np.zeros(len(LGRID))
    out = np.zeros(len(LGRID)); prev_n, prev = -1, 0.0
    for k, lam in enumerate(LGRID):
        m = img >= lam; n = int(m.sum())
        if n != prev_n:
            sl, ns = tp.label(m)
            prev = (sum(1 for c in range(1, ns + 1) if not tim[sl == c].any()) / ns) if ns else 0.0
            prev_n = n
        out[k] = prev
    return Lobj, out


def thresholds_all(Lin, Lout, Lobj, Lcm, a):
    ki, ko = crc_index(Lin, a, "nonincreasing"), crc_index(Lout, a, "nondecreasing")
    kc, kb = crc_index(Lcm, a, "nonincreasing"), crc_index(Lobj, a, "nondecreasing")
    return {"inner_pix": ki, "outer_pix": ko, "inner_top": kc, "outer_top": kb,
            "inner_both": max(ki, kc), "outer_both": min(ko, kb)}


def exact_lambda(Rn, G, alpha):
    """Exact CRC multiplier for grouped interval miscoverage (port of crc_interval_lambda.m)."""
    n = Rn.shape[1]; t = (alpha * (n + 1) - 1) / n
    W = G / np.maximum(G.sum(0, keepdims=True), 1) / n
    r, w = Rn[G], W[G]
    if t < 0:
        return r.max()
    o = np.argsort(-r); rs, cw = r[o], np.cumsum(w[o])
    k = np.where(cw <= t + 1e-15)[0]
    if k.size == 0:
        return rs[0]
    return 0.0 if k[-1] + 1 >= len(rs) else rs[k[-1] + 1]


def bayes_build(J, sigma, Dg, tau):
    Q = (Dg.T @ Dg).toarray() + 1e-3 * np.eye(J.shape[1])
    Sig = np.linalg.inv(J.T @ J / sigma ** 2 + Q / tau ** 2)
    return Sig @ J.T / sigma ** 2, np.sqrt(np.diag(Sig))


# ------------------------------------------------------------------ main
def run_tank(tank, root, gt_dir, rng):
    d = sio.loadmat(os.path.join(root, "data", f"kit_{tank}.mat"), squeeze_me=True)
    R, J, C = d["R"], d["Jp"], d["C"]
    Dg = d["Dg"].tocsr() if hasattr(d["Dg"], "tocsr") else d["Dg"]
    files = [str(x) for x in np.atleast_1d(d["files"])]
    Yr = np.atleast_2d(d["Yr"]).reshape(R.shape[1], -1)
    sig_rep, sig_oor = float(d["sig_rep"]), float(d["sig_oor"])
    # noise: out-of-range residual of the real data (as for KTC2023). Differences between
    # repeated water measurements are >99.9% along the homogeneous voltage pattern (a slow
    # change of the background conductivity), so they are not used as white noise.
    sigma = sig_oor
    params = np.loadtxt(os.path.join(root, "data", f"kit_phantoms_{tank}.csv"), delimiter=",", skiprows=1)
    XT = sim_truth(tank, params, C)[:, : d["Ysim"].shape[1]]       # quick runs simulate fewer phantoms
    Ys = d["Ysim"] + sigma * rng.standard_normal(d["Ysim"].shape)
    keep = np.any(XT != 0, 0); XT, Ys = XT[:, keep], Ys[:, keep]
    Y0 = np.asarray(d["Ysim"])[:, keep]                             # noise-free (for the BAE error model)
    Ts = XT != 0
    grid = KitGrid(C)
    N = Ys.shape[1]

    # ---- GREIT scores; orientation of the photos ----
    Gs, Gr = R @ Ys, R @ Yr
    Ss, Sr = rel_score(Gs), rel_score(Gr)
    if tank == "head":
        opts = [(fx, fy, True) for fx in (0, 1) for fy in (0, 1)]
    else:
        opts = [(0, 0, False), (1, 0, False)]     # photo up = +y fixed by the tank shape
    flip, reg = register(tank, files, C, gt_dir, Sr, opts)
    XR = real_truth(tank, files, C, gt_dir, flip); Tr = XR != 0
    info = dict(tank=tank, n_sim=N, n_real=len(files), sigma=sigma, sig_rep=sig_rep, sig_oor=sig_oor,
                flip=str(flip), reg_dice={str(k): round(v, 3) for k, v in reg.items()})
    print(f"\n== {TANK_NAMES[tank]}: {N} simulated, {len(files)} real; noise {sigma:.3g}; orientation {flip} "
          f"(Dice {reg})")

    # ---- loss curves ----
    Lin_s, Lout_s = seg_loss_curves(Ss, Ts); Lin_r, Lout_r = seg_loss_curves(Sr, Tr)
    imgs = [grid.image(Ss[:, i]) for i in range(N)]; tims = [grid.image(Ts[:, i]) for i in range(N)]
    imgr = [grid.image(Sr[:, j]) for j in range(len(files))]; timr = [grid.image(Tr[:, j]) for j in range(len(files))]
    oc_s = [obj_curves(a, b) for a, b in zip(imgs, tims)]; oc_r = [obj_curves(a, b) for a, b in zip(imgr, timr)]
    Lobj_s = np.array([o[0] for o in oc_s]); Lcomp_s = np.array([o[1] for o in oc_s])
    Lobj_r = np.array([o[0] for o in oc_r]); Lcomp_r = np.array([o[1] for o in oc_r])
    Lcm_s = np.maximum.accumulate(Lcomp_s[:, ::-1], axis=1)[:, ::-1]

    rows = []
    # (1) validity on the simulations themselves (200 random 50/50 splits)
    splits = [np.split(rng.permutation(N), [N // 2]) for _ in range(N_SPLITS)]
    for a in ALPHAS:
        acc = []
        nts = np.maximum(Ts.sum(0), 1)
        for cal, tst in splits:
            th = thresholds_all(Lin_s[cal], Lout_s[cal], Lobj_s[cal], Lcm_s[cal], a)
            acc.append([Lin_s[tst, th["inner_pix"]].mean(), Lout_s[tst, th["outer_pix"]].mean(),
                        Lobj_s[tst, th["outer_top"]].mean(), Lcomp_s[tst, th["inner_top"]].mean(),
                        np.mean((Ss[:, tst] >= LGRID[th["inner_pix"]]).sum(0) / nts[tst]),
                        np.mean((Ss[:, tst] >= LGRID[th["outer_pix"]]).sum(0) / nts[tst])])
        acc = np.mean(acc, 0)
        rows.append(dict(tank=tank, data="sim", alpha=a, method="conformal", spurious_inner=acc[0], missed_outer=acc[1],
                         obj_missed_outer=acc[2], comp_spurious_inner=acc[3], area_inner=acc[4], area_outer=acc[5]))
    s25s = [set_losses(Ss[:, i] >= 0.25, Ts[:, i]) for i in range(N)]
    rows.append(dict(tank=tank, data="sim", alpha=np.nan, method="GREIT 25%", spurious_inner=np.mean([s[0] for s in s25s]),
                     missed_outer=np.mean([s[1] for s in s25s]), area_inner=np.mean([s[2] for s in s25s])))
    # (2) calibrated on all simulations, tested on every real measurement
    sets, thr = {}, {}
    for a in ALPHAS:
        th = thresholds_all(Lin_s, Lout_s, Lobj_s, Lcm_s, a)
        k_in, k_out = th["inner_both"], th["outer_both"]
        rows.append(dict(tank=tank, data="real", alpha=a, method="conformal",
                         spurious_inner=Lin_r[:, th["inner_pix"]].mean(), missed_outer=Lout_r[:, th["outer_pix"]].mean(),
                         area_inner=np.mean([(Sr[:, j] >= LGRID[th["inner_pix"]]).sum() / max(Tr[:, j].sum(), 1) for j in range(len(files))]),
                         area_outer=np.mean([(Sr[:, j] >= LGRID[th["outer_pix"]]).sum() / max(Tr[:, j].sum(), 1) for j in range(len(files))]),
                         obj_missed_outer=Lobj_r[:, k_out].mean(), comp_spurious_inner=Lcomp_r[:, k_in].mean(),
                         lam_in=LGRID[k_in], lam_out=LGRID[k_out],
                         spurious_inner_both=Lin_r[:, k_in].mean(), missed_outer_both=Lout_r[:, k_out].mean()))
        sets[a] = (k_in, k_out); thr[a] = {k: int(v) for k, v in th.items()}
    s25 = [set_losses(Sr[:, j] >= 0.25, Tr[:, j]) for j in range(len(files))]
    rows.append(dict(tank=tank, data="real", alpha=np.nan, method="GREIT 25%", spurious_inner=np.mean([s[0] for s in s25]),
                     missed_outer=np.mean([s[1] for s in s25]), area_inner=np.mean([s[2] for s in s25])))

    # ---- established reconstructions (25% rule), tuned on simulations ----
    tune = slice(0, 60)
    Rgn, a_gn, e_gn = tune_linear(J, "gn", Ys[:, tune], XT[:, tune])
    Rtk, a_tk, e_tk = tune_linear(J, "tik", Ys[:, tune], XT[:, tune])
    mu, e_tv = tune_tv(J, Dg, sigma, Ys[:, tune], XT[:, tune])
    recs = {"Gauss-Newton": Rgn @ Yr, "Tikhonov": Rtk @ Yr, "TV": tv_recon(Yr, J, Dg, sigma, mu)}
    info.update(gn_weight=a_gn, tik_weight=a_tk, tv_mu=mu, rel_err=dict(gn=e_gn, tik=e_tk, tv=e_tv))

    # ---- segmentation metrics and topology per real measurement ----
    met = []
    masks = {"GREIT 25%": Sr >= 0.25, "Conformal inner": Sr >= LGRID[sets[0.10][0]],
             "Conformal outer": Sr >= LGRID[sets[0.10][1]]}
    for nm, X in recs.items():
        masks[nm + " 25%"] = rel_score(X) >= 0.25
    for nm, M in masks.items():
        for j, f in enumerate(files):
            m, t = M[:, j], Tr[:, j]
            r = region_metrics(m, t)
            mi, ti = grid.image(m), grid.image(t)
            ts = tp.topo_scores(mi, ti)
            mb, tb = mi.astype(bool), ti.astype(bool)
            bf = boundary_metrics(mb, tb, np.sqrt(grid.dxx * grid.dxy))["boundary_f1"]
            ss = ssim_metric(mb, tb, grid.tank)
            sp, ms, ar = set_losses(m, t)
            met.append(dict(tank=tank, file=f, method=nm, dice=r["dice"], iou=r["iou"], sensitivity=r["sensitivity"],
                            specificity=r["specificity"], precision=r["precision"], ssim=ss, boundary_f1=bf, spurious=sp, missed=ms, area=ar,
                            **{k: ts[k] for k in ("beta0", "beta1", "beta0_true", "count_exact", "object_recall",
                                                  "spurious_components", "merged_components")}))

    # ---- error bars: scaled GREIT, grouped adaptive conformal vs Bayes ----
    a_sc = float(np.sum(Gs * XT) / np.sum(Gs * Gs))
    Xg_s, Xg_r = a_sc * Gs, a_sc * Gr
    A_s = np.abs(Xg_s) >= 0.25 * np.abs(Xg_s).max(0, keepdims=True)
    A_r = np.abs(Xg_r) >= 0.25 * np.abs(Xg_r).max(0, keepdims=True)
    half = rng.permutation(N); fit, cal = half[: N // 2], half[N // 2:]
    E_s = np.abs(XT - Xg_s); E_r = np.abs(XR - Xg_r)
    c1, c0 = np.polyfit(np.abs(Xg_s[:, fit])[A_s[:, fit]], E_s[:, fit][A_s[:, fit]], 1)
    c0 = max(c0, 1e-3 * E_s[:, fit][A_s[:, fit]].mean()); c1 = max(c1, 0.0)
    U_s, U_r = c0 + c1 * np.abs(Xg_s), c0 + c1 * np.abs(Xg_r)
    taus = np.logspace(-4, 1, 21)
    errs = []
    for tau in taus:
        Gb, _ = bayes_build(J, sigma, Dg, tau)
        errs.append(np.mean(np.linalg.norm(Gb @ Ys[:, tune] - XT[:, tune], axis=0) / np.linalg.norm(XT[:, tune], axis=0)))
    tau = taus[int(np.argmin(errs))]
    Gb, sb = bayes_build(J, sigma, Dg, tau)
    Xb_r = Gb @ Yr
    info.update(scale_a=a_sc, c0=c0, c1=c1, bayes_tau=tau)
    A_b = np.abs(Xb_r) >= 0.25 * np.abs(Xb_r).max(0, keepdims=True)

    def miscov(E, half_w, G):
        out = []
        for j in range(E.shape[1]):
            g = G[:, j]
            out.append(np.mean(E[g, j] > half_w[g, j]) if g.any() else np.nan)
        return float(np.nanmean(out))

    for a in ALPHAS:
        lA = exact_lambda(E_s[:, cal] / U_s[:, cal], A_s[:, cal], a)
        lB = exact_lambda(E_s[:, cal] / U_s[:, cal], ~A_s[:, cal], a)
        W_r = np.where(A_r, lA, lB) * U_r
        z = {0.05: 1.959964, 0.10: 1.644854, 0.20: 1.281552}[a]
        Wb = z * np.repeat(sb[:, None], Yr.shape[1], 1)
        Eb = np.abs(XR - Xb_r)
        rows.append(dict(tank=tank, data="real", alpha=a, method="error bars",
                         conf_active=miscov(E_r, W_r, A_r), conf_background=miscov(E_r, W_r, ~A_r),
                         conf_true=miscov(E_r, W_r, Tr), conf_width_active=float(np.mean(2 * W_r[A_r])),
                         bayes_active=miscov(Eb, Wb, A_b), bayes_background=miscov(Eb, Wb, ~A_b),
                         bayes_true=miscov(Eb, Wb, Tr), bayes_all=miscov(Eb, Wb, np.ones_like(Tr))))
        # validity on simulations (one split: fit / calibrate / test on the rest is not possible with all used;
        # the calibration half is used, so report on the fitting half as an out-of-calibration check)
        W_s = np.where(A_s, lA, lB) * U_s
        rows[-1].update(sim_conf_active=miscov(E_s[:, fit], W_s[:, fit], A_s[:, fit]),
                        sim_conf_background=miscov(E_s[:, fit], W_s[:, fit], ~A_s[:, fit]))

    # ---- persistence-based counting ----
    TAU = np.round(np.arange(0, 1.0001, 0.01), 2)
    true_s = np.array([tp.label(t)[1] for t in tims]); true_r = np.array([tp.label(t)[1] for t in timr])
    prs = [tp.persistence0(im, grid.tank) for im in imgs]
    cnt_s = np.array([[tp.persistent_count(pr, t) for t in TAU] for pr in prs])
    jt = int(np.argmin(np.abs(cnt_s - true_s[:, None]).mean(0)))
    cnt_r = np.array([tp.persistent_count(tp.persistence0(im, grid.tank), TAU[jt]) for im in imgr])
    info.update(count_tau=TAU[jt], count_exact_real=float(np.mean(cnt_r == true_r)),
                count_exact_25=float(np.mean([tp.label(im >= 0.25)[1] == n for im, n in zip(imgr, true_r)])))
    keep_fig = dict(Sr=Sr, Tr=Tr, XR=XR, grid=grid, files=files, sets=sets, thr=thr, C=C)

    # ---- the remaining analyses of the simulation and KTC2023 experiments ----
    ctx = dict(tank=tank, N=N, files=files, J=J, R=R, Dg=Dg, sigma=sigma, Ys=Ys, Y0=Y0, Yr=Yr, XT=XT, XR=XR, Ts=Ts, Tr=Tr,
               Gs=Gs, Gr=Gr, Lin_s=Lin_s, Lout_s=Lout_s, Lin_r=Lin_r, Lout_r=Lout_r, a_sc=a_sc, fit=fit, cal=cal,
               tune=tune, taus=taus, bayes_tau=tau, tv_mu=mu, Xtv_r=recs["TV"])
    extra = run_extra(ctx, info)
    keep_fig["validity"] = extra.pop("validity")
    return rows, met, info, keep_fig, extra


# ------------------------------------------------------------------ remaining analyses
ZQ = {0.05: 1.959964, 0.10: 1.644854, 0.20: 1.281552}


def loss_curves_grid(S, T, grid):
    """Spurious area (capped at 1), missed fraction and area (relative to the true area) on any threshold grid."""
    N = S.shape[1]
    Lin, Lout, A = (np.zeros((N, len(grid))) for _ in range(3))
    for i in range(N):
        inside = S[:, i][:, None] >= grid[None, :]
        t = T[:, i][:, None]; nt = max(int(T[:, i].sum()), 1)
        Lin[i] = np.minimum((inside & ~t).sum(0) / nt, 1.0)
        Lout[i] = (~inside & t).sum(0) / nt
        A[i] = inside.sum(0) / nt
    return Lin, Lout, A


def miscov(E, W, G):
    out = [np.mean(E[G[:, j], j] > W[G[:, j], j]) for j in range(E.shape[1]) if G[:, j].any()]
    return float(np.mean(out)) if out else np.nan


def run_extra(c, info):
    """Analyses of the simulation and KTC2023 experiments, repeated on one KIT tank:
    validity curves, real-data (leave-one-setup-out) calibration and the noise-normalised
    score, conformal sets of other reconstructions, error bars with four point estimates
    (incl. the Bayesian approximation error approach), and scalar intervals."""
    tank, N, J, Dg, sigma = c["tank"], c["N"], c["J"], c["Dg"], c["sigma"]
    Ys, Yr, XT, XR, Ts, Tr = c["Ys"], c["Yr"], c["XT"], c["XR"], c["Ts"], c["Tr"]
    nr = Yr.shape[1]
    rng2 = np.random.default_rng(SEED + 1000 + TANKS.index(tank))
    out = {"realcal": [], "othersets": [], "errbars": [], "region": []}

    # (a) realised risk versus alpha (figure)
    AG = np.round(np.arange(0.02, 0.3001, 0.02), 2)
    spl = [np.split(rng2.permutation(N), [N // 2]) for _ in range(100)]
    val = {k: [] for k in ("sim_in", "sim_out", "real_in", "real_out")}
    for a in AG:
        si, so = [], []
        for cal, tst in spl:
            si.append(c["Lin_s"][tst, crc_index(c["Lin_s"][cal], a, "nonincreasing")].mean())
            so.append(c["Lout_s"][tst, crc_index(c["Lout_s"][cal], a, "nondecreasing")].mean())
        val["sim_in"].append(np.mean(si)); val["sim_out"].append(np.mean(so))
        val["real_in"].append(c["Lin_r"][:, crc_index(c["Lin_s"], a, "nonincreasing")].mean())
        val["real_out"].append(c["Lout_r"][:, crc_index(c["Lout_s"], a, "nondecreasing")].mean())
    val = {k: np.array(v) for k, v in val.items()}; val["alpha"] = AG

    # (b) relative and noise-normalised scores; calibration on simulations and on the real
    #     measurements (leave one setup out: repeats of the same setup are not independent)
    setups = np.array([photo_name(f) for f in c["files"]]); us = list(dict.fromkeys(setups))
    sig_px = sigma * np.sqrt(np.sum(c["R"] ** 2, 1))
    for kind in ("rel", "snr"):
        if kind == "rel":
            Ss, Sr = rel_score(c["Gs"]), rel_score(c["Gr"]); grid = LGRID
        else:
            Ss, Sr = np.abs(c["Gs"]) / sig_px[:, None], np.abs(c["Gr"]) / sig_px[:, None]
            grid = np.linspace(0, 1.0001 * max(Ss.max(), Sr.max()), len(LGRID))
        Lis, Los, _ = loss_curves_grid(Ss, Ts, grid); Lir, Lor, Ar = loss_curves_grid(Sr, Tr, grid)
        for a in ALPHAS:
            ki, ko = crc_index(Lis, a, "nonincreasing"), crc_index(Los, a, "nondecreasing")
            out["realcal"].append(dict(tank=tank, score=kind, alpha=a, method="sim-calibrated", n_cal=N,
                                       spurious_inner=Lir[:, ki].mean(), missed_outer=Lor[:, ko].mean(),
                                       area_inner=Ar[:, ki].mean(), area_outer=Ar[:, ko].mean()))
            if len(us) < 2:
                continue
            ri, ro, ai, ao, nc = (np.zeros(nr) for _ in range(5))
            for u in us:
                h = setups == u; cl = ~h
                ki, ko = crc_index(Lir[cl], a, "nonincreasing"), crc_index(Lor[cl], a, "nondecreasing")
                ri[h], ro[h], ai[h], ao[h], nc[h] = Lir[h, ki], Lor[h, ko], Ar[h, ki], Ar[h, ko], cl.sum()
            out["realcal"].append(dict(tank=tank, score=kind, alpha=a, method="real leave-one-setup-out",
                                       n_cal=float(nc.mean()), spurious_inner=ri.mean(), missed_outer=ro.mean(),
                                       area_inner=ai.mean(), area_outer=ao.mean()))

    # point estimates: scaled GREIT, Bayes, BAE, TV (simulated and real)
    Q = (Dg.T @ Dg).toarray() + 1e-3 * np.eye(J.shape[1])
    tau = c["bayes_tau"]
    Sig_b = np.linalg.inv(J.T @ J / sigma ** 2 + Q / tau ** 2); Kb = Sig_b @ J.T / sigma ** 2
    # BAE: mean and covariance of the model error y - J x from 150 noise-free simulations of the fine mesh
    st = np.arange(60, min(210, N))
    Eps = c["Y0"][:, st] - J @ XT[:, st]
    em = Eps.mean(1); Gi = np.linalg.inv(sigma ** 2 * np.eye(J.shape[0]) + np.cov(Eps))
    tn = c["tune"]; errs = []
    JG = J.T @ Gi; JGJ = JG @ J
    for t in c["taus"]:
        Xe = np.linalg.solve(JGJ + Q / t ** 2, JG @ (Ys[:, tn] - em[:, None]))
        errs.append(np.mean(np.linalg.norm(Xe - XT[:, tn], axis=0) / np.linalg.norm(XT[:, tn], axis=0)))
    tau_e = c["taus"][int(np.argmin(errs))]
    Sig_e = np.linalg.inv(JGJ + Q / tau_e ** 2); Ke = Sig_e @ JG
    info.update(bae_tau=float(tau_e), bae_rel_err=float(min(errs)), bae_model_error_rel=float(
        np.mean(np.linalg.norm(Eps, axis=0) / np.linalg.norm(c["Y0"][:, st], axis=0))))
    print("   TV on the simulated phantoms ...")
    est = {"GREIT": (c["a_sc"] * c["Gs"], c["a_sc"] * c["Gr"]),
           "Bayes": (Kb @ Ys, Kb @ Yr),
           "BAE": (Ke @ (Ys - em[:, None]), Ke @ (Yr - em[:, None])),
           "TV": (tv_recon(Ys, J, Dg, sigma, c["tv_mu"]), c["Xtv_r"])}

    # (c) conformal sets from the other reconstructions (relative score, pixel losses)
    spl2 = [np.split(rng2.permutation(N), [N // 2]) for _ in range(N_SPLITS)]
    for nm, (Xs, Xr) in est.items():
        Lis, Los = seg_loss_curves(rel_score(Xs), Ts); Lir, Lor = seg_loss_curves(rel_score(Xr), Tr)
        for a in ALPHAS:
            v = np.mean([[Lis[t_, crc_index(Lis[c_], a, "nonincreasing")].mean(),
                          Los[t_, crc_index(Los[c_], a, "nondecreasing")].mean()] for c_, t_ in spl2], 0)
            ki, ko = crc_index(Lis, a, "nonincreasing"), crc_index(Los, a, "nondecreasing")
            out["othersets"].append(dict(tank=tank, estimate=nm, alpha=a, sim_spurious_inner=v[0], sim_missed_outer=v[1],
                                         real_spurious_inner=Lir[:, ki].mean(), real_missed_outer=Lor[:, ko].mean()))
        out["othersets"].append(dict(tank=tank, estimate=nm, alpha=np.nan, sim_spurious_inner=Lis[:, I25].mean(),
                                     sim_missed_outer=Los[:, I25].mean(), real_spurious_inner=Lir[:, I25].mean(),
                                     real_missed_outer=Lor[:, I25].mean()))

    # (d) pixel error bars: credible intervals and three conformal variants per point estimate
    fit, cal = c["fit"], c["cal"]
    hc = [np.split(rng2.permutation(len(cal)), [len(cal) // 2]) for _ in range(N_SPLITS)]
    sd = {"Bayes": np.sqrt(np.diag(Sig_b)), "BAE": np.sqrt(np.diag(Sig_e))}
    for nm, (Xs, Xr) in est.items():
        As = np.abs(Xs) >= 0.25 * np.abs(Xs).max(0, keepdims=True)
        Ar_ = np.abs(Xr) >= 0.25 * np.abs(Xr).max(0, keepdims=True)
        Es, Er = np.abs(XT - Xs), np.abs(XR - Xr)
        c1, c0 = np.polyfit(np.abs(Xs[:, fit])[As[:, fit]], Es[:, fit][As[:, fit]], 1)
        c0 = max(c0, 1e-3 * Es[:, fit][As[:, fit]].mean()); c1 = max(c1, 0.0)
        Us, Ur = c0 + c1 * np.abs(Xs), c0 + c1 * np.abs(Xr)
        variants = {"CRC grp adaptive": (Us, Ur, True), "CRC grouped": (np.ones_like(Xs), np.ones_like(Xr), True),
                    "CRC all-pixels": (np.ones_like(Xs), np.ones_like(Xr), False)}
        if nm in sd:
            variants[nm + " credible"] = None
        for vn, vv in variants.items():
            for a in ALPHAS:
                if vv is None:                                   # model-based credible interval
                    Ws = np.repeat(ZQ[a] * sd[nm][:, None], N, 1); Wr = np.repeat(ZQ[a] * sd[nm][:, None], nr, 1)
                    sim_act = miscov(Es, Ws, As); sim_bg = miscov(Es, Ws, ~As)
                else:
                    U_s, U_r, grouped = vv
                    Rn = Es / U_s
                    def lams(ix):
                        if grouped:
                            return exact_lambda(Rn[:, ix], As[:, ix], a), exact_lambda(Rn[:, ix], ~As[:, ix], a)
                        l_ = exact_lambda(Rn[:, ix], np.ones_like(As[:, ix]), a); return l_, l_
                    lA, lB = lams(cal)
                    Wr = np.where(Ar_, lA, lB) * U_r
                    sv = []
                    for c_, t_ in hc:                            # validity on held-out simulations
                        ci, ti = cal[c_], cal[t_]; la, lb = lams(ci)
                        W_ = np.where(As[:, ti], la, lb) * U_s[:, ti]
                        sv.append([miscov(Es[:, ti], W_, As[:, ti]), miscov(Es[:, ti], W_, ~As[:, ti])])
                    sim_act, sim_bg = np.mean(sv, 0)
                out["errbars"].append(dict(tank=tank, estimate=nm, method=vn, alpha=a,
                                           sim_active=sim_act, sim_background=sim_bg,
                                           real_all=miscov(Er, Wr, np.ones_like(Tr)), real_active=miscov(Er, Wr, Ar_),
                                           real_background=miscov(Er, Wr, ~Ar_), real_true=miscov(Er, Wr, Tr),
                                           width_active=float(np.mean(2 * Wr[Ar_])),
                                           width_true=float(np.mean(2 * Wr[Tr]))))

    # (e) scalar summaries: total conductivity change and anomaly area
    same_s = np.array([len(np.unique(np.sign(XT[XT[:, i] != 0, i]))) == 1 for i in range(N)])
    same_r = np.array([len(np.unique(np.sign(XR[XR[:, j] != 0, j]))) == 1 for j in range(nr)])
    q_s = {"total": XT.sum(0), "area": Ts.mean(0)}; q_r = {"total": XR.sum(0), "area": Tr.mean(0)}
    for qn in ("total", "area"):
        sel_s = np.where(same_s)[0] if qn == "total" else np.arange(N)
        sel_r = np.where(same_r)[0] if qn == "total" else np.arange(nr)
        qs, qr = q_s[qn], q_r[qn]
        for a in ALPHAS:
            if qn == "total":
                for nm, Sg in (("Bayes", Sig_b), ("BAE", Sig_e)):
                    hw = ZQ[a] * np.sqrt(Sg.sum()); Xs, Xr = est[nm]
                    out["region"].append(dict(tank=tank, quantity=qn, estimate=nm, method=nm + " credible", alpha=a,
                                              n_sim=len(sel_s), n_real=len(sel_r),
                                              sim_miscov=np.mean(np.abs(qs[sel_s] - Xs[:, sel_s].sum(0)) > hw),
                                              real_miscov=np.mean(np.abs(qr[sel_r] - Xr[:, sel_r].sum(0)) > hw) if len(sel_r) else np.nan,
                                              real_rel_width=np.median(2 * hw / np.abs(qr[sel_r])) if len(sel_r) else np.nan))
            for nm, (Xs, Xr) in est.items():
                if qn == "total":
                    hs, hr = Xs.sum(0), Xr.sum(0)
                else:
                    hs = np.mean(np.abs(Xs) >= 0.25 * np.abs(Xs).max(0, keepdims=True), 0)
                    hr = np.mean(np.abs(Xr) >= 0.25 * np.abs(Xr).max(0, keepdims=True), 0)
                def calib(ix):
                    h = len(ix) // 2; cf, cc = ix[:h], ix[h:]
                    sl = (hs[cf] @ qs[cf]) / max(hs[cf] @ hs[cf], 1e-30); fl = 0.05 * np.median(np.abs(qs[cf]))
                    sc = lambda v: np.maximum(np.abs(sl * v), fl)
                    r = np.abs(qs[cc] - sl * hs[cc]) / sc(hs[cc])
                    lam = exact_lambda(r[None, :], np.ones((1, len(cc)), bool), a)
                    return sl, sc, lam
                mis = []
                for _ in range(N_SPLITS):
                    p_ = rng2.permutation(sel_s); h = len(p_) // 2; ci, ti = p_[:h], p_[h:]
                    sl, sc, lam = calib(ci)
                    mis.append(np.mean(np.abs(qs[ti] - sl * hs[ti]) > lam * sc(hs[ti])))
                sl, sc, lam = calib(rng2.permutation(sel_s))
                if len(sel_r):
                    hw = lam * sc(hr[sel_r])
                    rm = np.mean(np.abs(qr[sel_r] - sl * hr[sel_r]) > hw); rw = np.median(2 * hw / np.abs(qr[sel_r]))
                else:
                    rm = rw = np.nan
                out["region"].append(dict(tank=tank, quantity=qn, estimate=nm, method="CRC", alpha=a,
                                          n_sim=len(sel_s), n_real=len(sel_r), sim_miscov=np.mean(mis),
                                          real_miscov=rm, real_rel_width=rw))
    out["validity"] = val
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    ap.add_argument("--gt", default=None, help="folder with the photo ground truths (default data/kit_gt)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--tanks", default="cyl,chest,head")
    a = ap.parse_args()
    gt = a.gt or os.path.join(a.root, "data", "kit_gt")
    out = a.out or os.path.join(a.root, "results"); os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(SEED)
    import pandas as pd
    allrows, allmet, infos, figs, extras = [], [], {}, {}, {}
    for t in a.tanks.split(","):
        rows, met, info, fg, ex = run_tank(t, a.root, gt, rng)
        allrows += rows; allmet += met; infos[t] = info; figs[t] = fg
        for k, v in ex.items():
            extras.setdefault(k, []).extend(v)
    pd.DataFrame(allrows).to_csv(os.path.join(out, "exp8_kit_sets.csv"), index=False)
    pd.DataFrame(allmet).to_csv(os.path.join(out, "exp8_kit_metrics.csv"), index=False)
    json.dump(infos, open(os.path.join(out, "exp8_kit_info.json"), "w"), indent=1, default=float)
    np.save(os.path.join(out, "exp8_kit_figdata.npy"), figs, allow_pickle=True)
    for k, v in extras.items():
        pd.DataFrame(v).to_csv(os.path.join(out, f"exp8_kit_{k}.csv"), index=False)
        print(f"\n--- {k} ---\n" + pd.DataFrame(v).round(3).to_string())
    print(pd.DataFrame(allrows).round(3).to_string())


if __name__ == "__main__":
    main()
