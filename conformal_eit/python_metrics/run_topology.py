"""Experiment 7: topology-aware conformal anomaly segmentation.

Level 1 (evaluation): Betti numbers, object-level hits / misses / spurious and merged
  components, perimeter and compactness of every anomaly set.
Level 2 (persistence): 0-dimensional persistent homology of each GREIT image; the number
  of components whose persistence exceeds a threshold tau (tau chosen on the calibration
  phantoms) estimates the number of anomalies automatically.
Level 3 (guarantees): two object-level conformal risk control losses,
    outer set:  L_obj(lambda)  = fraction of true objects with no pixel in S(lambda)
                (non-decreasing in lambda, so CRC applies directly)
    inner set:  L_comp(lambda) = fraction of components of S(lambda) touching no true object,
                monotonised as sup_{lambda' >= lambda} L_comp(lambda') (an upper bound, so
                the guarantee carries over)
  and the combination with the pixel losses (stricter of the two thresholds: both hold).

Uses the data cached by main_conformal.m / run_exp3.m and, for the Gauss-Newton,
Tikhonov and TV columns, data/exp6_recon_cache.npz written by run_comparison.py.

    python run_topology.py
Writes results/exp7_topology_sets.csv (Table 6 and the guarantee check),
exp7_topology_counting.csv (persistence-based counting) and fig_topology.png (Figure 5).
About 3 minutes.
"""
import argparse, os
import h5py
import numpy as np
from run_seg_metrics import (CAL_FRAC, I25, LGRID, N_SPLITS, SEED, Grid, crc_index, load_ktc, load_ops,
                             rel_score, seg_loss_curves)
import topology as tp

ALPHAS = [0.05, 0.10, 0.20]
TAU_GRID = np.linspace(0.0, 1.0, 101)
SETS = ["greit25", "inner_pix", "outer_pix", "inner_top", "outer_top", "inner_both", "outer_both"]
TOPO_KEYS = ["beta0", "beta0_true", "beta1", "betti0_err", "betti1_err", "count_exact", "object_recall",
             "missed_objects", "spurious_components", "spurious_fraction", "merged_components",
             "perimeter_ratio", "compactness", "compactness_true"]
RISK_KEYS = ["pix_spurious", "pix_missed", "obj_missed", "comp_spurious", "area"]


class Phantoms:
    """Scores, truths and all loss curves for one dataset."""

    def __init__(self, S, T, grid):
        self.S, self.T, self.grid = S, T, grid
        self.N = S.shape[1]
        self.img = [grid.image(S[:, i]) for i in range(self.N)]
        self.tim = [grid.image(T[:, i].astype(float)) > 0.5 for i in range(self.N)]
        self.Lin, self.Lout = seg_loss_curves(S, T)
        self.Lobj = np.zeros((self.N, len(LGRID))); self.Lcomp = np.zeros_like(self.Lobj)
        self.pairs = []
        for i in range(self.N):
            tl, nt = tp.label(self.tim[i])
            peaks = np.array([self.img[i][tl == j].max() for j in range(1, nt + 1)])
            self.Lobj[i] = (peaks[None, :] < LGRID[:, None]).mean(1) if nt else 0.0
            self.Lcomp[i] = self._comp_curve(i)
            self.pairs.append(tp.persistence0(self.img[i], grid.tank))
        self.Lcomp_mono = np.maximum.accumulate(self.Lcomp[:, ::-1], axis=1)[:, ::-1]
        self.cache = {}

    def _comp_curve(self, i):
        out = np.zeros(len(LGRID)); prev_n, prev = -1, 0.0
        for k, lam in enumerate(LGRID):
            m = self.img[i] >= lam
            n = int(m.sum())
            if n != prev_n:
                sl, ns = tp.label(m)
                prev = (sum(1 for c in range(1, ns + 1) if not self.tim[i][sl == c].any()) / ns) if ns else 0.0
                prev_n = n
            out[k] = prev
        return out

    def scores(self, i, k):
        if (i, k) not in self.cache:
            d = tp.topo_scores(self.img[i] >= LGRID[k], self.tim[i])
            d.update(pix_spurious=self.Lin[i, k], pix_missed=self.Lout[i, k], obj_missed=self.Lobj[i, k],
                     comp_spurious=self.Lcomp[i, k],
                     area=(self.img[i] >= LGRID[k]).sum() / max(self.tim[i].sum(), 1))
            self.cache[(i, k)] = d
        return self.cache[(i, k)]

    def mask_scores(self, i, mask_vec):
        S = self.grid.image(mask_vec.astype(float)) > 0.5
        return tp.topo_scores(S, self.tim[i])


def thresholds(P, cal, a):
    ki_p = crc_index(P.Lin[cal], a, "nonincreasing"); ko_p = crc_index(P.Lout[cal], a, "nondecreasing")
    ki_t = crc_index(P.Lcomp_mono[cal], a, "nonincreasing"); ko_t = crc_index(P.Lobj[cal], a, "nondecreasing")
    return {"greit25": I25, "inner_pix": ki_p, "outer_pix": ko_p, "inner_top": ki_t, "outer_top": ko_t,
            "inner_both": max(ki_p, ki_t), "outer_both": min(ko_p, ko_t)}


def mean_dict(ds):
    keys = ds[0].keys()
    return {k: float(np.nanmean([d[k] for d in ds])) for k in keys}


def evaluate(P, splits, extra_masks=None):
    rows = {}
    for a in ALPHAS:
        acc = {m: [] for m in SETS}; lam = {m: [] for m in SETS}
        for cal, tst in splits:
            th = thresholds(P, cal, a)
            for m in SETS:
                acc[m].append(mean_dict([P.scores(i, th[m]) for i in tst])); lam[m].append(LGRID[th[m]])
        for m in SETS:
            d = mean_dict(acc[m]); d["threshold"] = float(np.mean(lam[m]))
            rows[(a, m)] = d
    for name, M in (extra_masks or {}).items():          # 25% sets of other reconstructions
        per = [P.mask_scores(i, M[:, i]) for i in range(P.N)]
        per_split = [mean_dict([per[i] for i in tst]) for _, tst in splits]
        d = mean_dict(per_split); d["threshold"] = 0.25
        rows[(np.nan, name)] = d
    return rows


def counting(P, splits):
    """Automatic anomaly count from persistence, tau chosen on the calibration phantoms."""
    true_n = np.array([tp.label(t)[1] for t in P.tim])
    cnt = np.array([[tp.persistent_count(pr, t) for t in TAU_GRID] for pr in P.pairs])      # N x tau
    err = np.abs(cnt - true_n[:, None])
    res = {"mae": [], "exact": [], "tau": []}
    for cal, tst in splits:
        j = int(np.argmin(err[cal].mean(0)))
        res["tau"].append(TAU_GRID[j]); res["mae"].append(err[tst, j].mean()); res["exact"].append((err[tst, j] == 0).mean())
    return {k: float(np.mean(v)) for k, v in res.items()}, true_n


def load_level(root, lv):
    data = os.path.join(root, "conformal_eit", "data")
    R, C, dx = load_ops(os.path.join(data, "conf_ops_b3cr.mat"))
    with h5py.File(os.path.join(data, f"conf_level{lv}.mat"), "r") as f:
        Y, T = f["D"]["Y"][()].T, f["D"]["T"][()].T.astype(bool)
    return rel_score(R @ Y), T, Grid(C, dx)


def run(root):
    results, counts = {}, {}
    cache_fn = os.path.join(root, "conformal_eit", "data", "exp6_recon_cache.npz")
    cache = np.load(cache_fn) if os.path.exists(cache_fn) else None
    if cache is None:
        print("   (data/exp6_recon_cache.npz not found: run run_comparison.py first for the Gauss-Newton,"
              " Tikhonov and TV columns)")
    for L, lv in enumerate(range(4), start=1):
        S, T, grid = load_level(root, lv)
        P = Phantoms(S, T, grid); n = P.N; nc = int(round(CAL_FRAC * n))
        rng = np.random.default_rng(SEED + L)
        splits = [(p[:nc], p[nc:]) for p in (rng.permutation(n) for _ in range(N_SPLITS))]
        extra = None
        if lv == 3 and cache is not None:
            extra = {m: rel_score(cache[f"sim_level3_{m}"]) >= LGRID[I25] for m in ("gn", "tikhonov", "tv")}
        results[f"sim_level{lv}"] = evaluate(P, splits, extra)
        counts[f"sim_level{lv}"] = counting(P, splits)[0]
        print(f"   simulated level {lv}: {n} phantoms, true objects per phantom "
              f"{np.mean([tp.label(t)[1] for t in P.tim]):.2f}")
    K = load_ktc(root)
    if K is not None:
        P = Phantoms(rel_score(K["X"]), K["T"], K["grid"]); n = P.N
        splits = [(np.array([i for i in range(n) if i != j]), np.array([j])) for j in range(n)]
        extra = None
        if cache is not None:
            extra = {m: rel_score(cache[f"ktc_real_{m}"]) >= LGRID[I25] for m in ("gn", "tikhonov", "tv")}
        results["ktc_real"] = evaluate(P, splits, extra)
        counts["ktc_real"], true_n = counting(P, splits)
        print(f"   real KTC2023: {n} phantoms, true objects per phantom {true_n.mean():.2f} (range {true_n.min()}-{true_n.max()})")
        results["_ktc_phantoms"] = (P, K)
    return results, counts


# ---------- output ----------
def write(results, counts, out):
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "exp7_topology_sets.csv"), "w") as f:
        f.write("dataset,alpha,method,metric,value\n")
        for ds, rows in results.items():
            if ds.startswith("_"):
                continue
            for (a, m), d in rows.items():
                for k, v in d.items():
                    f.write(f"{ds},{'' if np.isnan(a) else a},{m},{k},{v:.6f}\n")
    with open(os.path.join(out, "exp7_topology_counting.csv"), "w") as f:
        f.write("dataset,tau,mae,exact\n")
        for ds, c in counts.items():
            f.write(f"{ds},{c['tau']:.4f},{c['mae']:.6f},{c['exact']:.6f}\n")
    show = ["threshold"] + RISK_KEYS + ["beta0", "beta0_true", "betti0_err", "count_exact", "object_recall",
                                        "missed_objects", "spurious_components", "merged_components", "beta1", "compactness"]
    for ds, rows in results.items():
        if ds.startswith("_"):
            continue
        print(f"\n{ds}  (alpha = 0.10; other reconstructions: 25% rule)")
        print(f"{'set':12s}" + "".join(f"{k[:10]:>11s}" for k in show))
        for (a, m), d in rows.items():
            if np.isnan(a) or abs(a - 0.10) < 1e-9:
                print(f"{m:12s}" + "".join(f"{d.get(k, np.nan):11.3f}" for k in show))
        print("   guarantee check (realised risk at alpha 0.05 / 0.10 / 0.20):")
        for m, k in (("inner_top", "comp_spurious"), ("outer_top", "obj_missed"), ("inner_both", "comp_spurious"),
                     ("inner_both", "pix_spurious"), ("outer_both", "obj_missed"), ("outer_both", "pix_missed")):
            print(f"      {m:11s} {k:14s}" + "".join(f"{rows[(a, m)][k]:8.3f}" for a in ALPHAS))
    print("\nautomatic counting from persistence (tau chosen on calibration phantoms):")
    for ds, c in counts.items():
        print(f"   {ds:11s} tau {c['tau']:.3f}  exact {c['exact']:.3f}  mean abs error {c['mae']:.3f}")


def figure(results, out, alpha=0.10, show=("data1", "data17", "data24", "data9")):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    if "_ktc_phantoms" not in results:
        return
    P, K = results["_ktc_phantoms"]; names = K["names"]
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"]})
    fig, axs = plt.subplots(2, len(show), figsize=(2.0 * len(show), 4.5))
    cmap = ListedColormap([(1, 1, 1, 0), (0.88, 0.88, 0.88), (0.60, 0.78, 0.95), (0.85, 0.55, 0.10), (0.75, 0.10, 0.10),
                           (0.96, 0.66, 0.66)])
    for c, nm in enumerate(show):
        j = names.index(nm); cal = np.array([i for i in range(P.N) if i != j])
        th = thresholds(P, cal, alpha)
        lin, lout = LGRID[th["inner_both"]], LGRID[th["outer_both"]]
        pr = P.pairs[j]; ax = axs[0, c]
        ax.plot([0, 1], [0, 1], color="0.6", lw=0.8)
        ax.scatter(pr[:, 1], pr[:, 0], s=14, color="#1f4e9c", zorder=3)
        ax.axhline(lin, color="#14408f", lw=1, ls="--"); ax.axhline(lout, color="#7fb0e6", lw=1, ls="--")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.03); ax.set_aspect("equal")
        ax.set_xlabel("death level", fontsize=8)
        if c == 0:
            ax.set_ylabel("birth level", fontsize=8)
        ax.tick_params(labelsize=7); ax.set_title(nm, fontsize=9, fontweight="bold")
        # component map of the outer set
        S = P.img[j] >= lout; Tm = P.tim[j]
        sl, ns = tp.label(S, min_size=1); tl, nt = tp.label(Tm)
        m = np.where(P.grid.tank, 1, 0).astype(float)
        for cc in range(1, ns + 1):
            m[sl == cc] = 2 if Tm[sl == cc].any() else 3
        for o in range(1, nt + 1):
            if not S[tl == o].any():
                m[tl == o] = 4                      # anomaly missed entirely
            else:
                m[(tl == o) & ~S] = 5               # uncovered pixels of an anomaly that was found
        m[Tm & (tl == 0) & ~S] = 5                  # uncovered pixels of tiny truth fragments
        ax = axs[1, c]; ax.imshow(m, origin="lower", cmap=cmap, vmin=-0.5, vmax=5.5, interpolation="nearest")
        ax.contour(Tm.astype(float), levels=[0.5], colors="k", linewidths=0.7, origin="lower")
        ax.axis("off")
        o = tp.object_stats(S, Tm)
        ax.set_title(f"$\\beta_0$={o['n_comp']}, anomalies found {o['n_hit']}/{o['n_true']}", fontsize=8)
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], color="#14408f", ls="--", label=r"$\lambda_{in}$ (inner set)"),
                        Line2D([], [], color="#7fb0e6", ls="--", label=r"$\lambda_{out}$ (outer set)"),
                        Patch(facecolor=(0.60, 0.78, 0.95), label="outer-set component on an anomaly"),
                        Patch(facecolor=(0.85, 0.55, 0.10), label="spurious component"),
                        Patch(facecolor=(0.96, 0.66, 0.66), label="uncovered part of a found anomaly"),
                        Patch(facecolor=(0.75, 0.10, 0.10), label="anomaly missed entirely"),
                        Patch(facecolor="white", edgecolor="k", label="true anomaly outline")],
               loc="lower center", ncol=3, frameon=False, fontsize=7.5)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.95, bottom=0.16, wspace=0.35, hspace=0.38)
    fig.savefig(os.path.join(out, "fig_topology.png"), dpi=300, facecolor="w")
    print(f"> Saved {os.path.join(out, 'fig_topology.png')}")


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.abspath(os.path.join(here, "..", "..")))
    ap.add_argument("--out", default=None)
    ap.add_argument("--figure_only", action="store_true", help="only redraw fig_topology.png (real data)")
    a = ap.parse_args()
    out = a.out or os.path.join(a.root, "conformal_eit", "results")
    print("> Experiment 7: topology-aware conformal segmentation")
    if a.figure_only:
        K = load_ktc(a.root)
        figure({"_ktc_phantoms": (Phantoms(rel_score(K["X"]), K["T"], K["grid"]), K)}, out)
    else:
        res, cnt = run(a.root)
        write(res, cnt, out)
        figure(res, out)
