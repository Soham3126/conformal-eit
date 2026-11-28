"""Figures of Experiment 8 (KIT4/KIT5), read from results/exp8_kit_figdata.npy written by run_kit.py:
  fig_kit_examples.png  photograph, ground truth, GREIT score and conformal sets (alpha = 0.10,
                        calibrated on simulations) for six real measurements
  fig_kit_topology.png  persistence diagrams and outer-set components for the same measurements
  fig_kit_validity.png  realised spurious area / missed fraction versus alpha, simulations and real data
"""
import argparse, os, sys
import numpy as np
from PIL import Image, ImageOps
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_seg_metrics import LGRID                     # noqa: E402
from run_kit import KitGrid, photo_name               # noqa: E402,F401  (needed to unpickle)
from kit_photo_gt import LANDMARKS                    # noqa: E402
import topology as tp                                 # noqa: E402

C_BG, C_INNER, C_OUTER, C_MISS = (0.93, 0.93, 0.93), (0.08, 0.30, 0.65), (0.55, 0.75, 0.95), (0.85, 0.15, 0.15)
SHOW = [("cyl", "1o1_AgarCylinderPhantom_2Incs.mat", "Cylinder"),
        ("chest", "2o1_AgarChestPhantom_Inc_all_1.mat", "Chest, intact"),
        ("chest", "2o3_AgarChestPhantom_Inc_highCondPiece_1.mat", "Chest, conductive piece"),
        ("head", "3o12_HeadPhantom_Middle_LargeInc_1.mat", "Head, middle"),
        ("head", "3o22_HeadPhantom_Back_LargeInc.mat", "Head, back"),
        ("head", "3o35_HeadPhantom_Front_Skull_LargeInc_1.mat", "Head, front, skull")]
SUB = {"cyl": "AgarCylinderPhantom", "chest": "AgarChestPhantom", "head": "HeadPhantom"}


def photo_crop(raw, tank, stem):
    d = os.path.join(raw, SUB[tank], "Photos")
    f = [x for x in os.listdir(d) if x.startswith(stem)][0]
    im = ImageOps.exif_transpose(Image.open(os.path.join(d, f))).convert("RGB")
    if tank == "head":
        key = "head_1891" if im.width == 1891 else "head_2520"
        l, r, t, b = LANDMARKS[key]
        if im.width == 402:
            s = 402 / 2520; l, r, t, b = (x * s for x in (l, r, t, b))
    else:
        l, r, t, b = LANDMARKS[stem]
    pad = 0.03 * (r - l)
    return np.asarray(im.crop((int(l - pad), int(t - pad), int(r + pad), int(b + pad))))


def to_display(img, tank, flip):
    """model-grid image -> orientation of the photograph."""
    out = img
    if tank == "head":                     # photo horizontal = model y, photo up = model x
        fx, fy, _ = flip
        if fx: out = out[:, ::-1]
        if fy: out = out[::-1, :]
        out = out.T
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    ap.add_argument("--raw", default=None, help="unzipped KIT archives (default data/kit_download)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    raw = a.raw or os.path.join(a.root, "data", "kit_download")
    res = a.out or os.path.join(a.root, "results")
    figs = np.load(os.path.join(res, "exp8_kit_figdata.npy"), allow_pickle=True).item()
    import json
    info = json.load(open(os.path.join(res, "exp8_kit_info.json")))
    n = len(SHOW)
    fig, axs = plt.subplots(4, n, figsize=(2.15 * n, 8.4), gridspec_kw=dict(hspace=0.08, wspace=0.06))
    for c, (tank, f, title) in enumerate(SHOW):
        F = figs[tank]; g = F["grid"]; j = F["files"].index(f)
        flip = tuple(int(v) if v not in ("True", "False") else v == "True"
                     for v in info[tank]["flip"].strip("()").replace(" ", "").split(","))
        ki, ko = F["sets"][0.10]
        s, t, x = F["Sr"][:, j], F["Tr"][:, j], F["XR"][:, j]
        mask = ~g.tank
        e = g.extent
        ext = [e[2], e[3], e[0], e[1]] if tank == "head" else e
        axs[0, c].imshow(photo_crop(raw, tank, photo_name(f)))
        axs[0, c].set_title(title, fontsize=9)
        gt = np.where(mask, np.nan, g.image(x, fill=0.0))
        vm = max(np.abs(x).max(), 1e-9)
        axs[1, c].imshow(to_display(gt, tank, flip), origin="lower", cmap="RdBu_r", vmin=-vm, vmax=vm, extent=ext)
        sc = np.where(mask, np.nan, g.image(s, fill=0.0))
        axs[2, c].imshow(to_display(sc, tank, flip), origin="lower", cmap="viridis", vmin=0, vmax=1, extent=ext)
        cat = np.zeros(len(s)); cat[s >= LGRID[ko]] = 1; cat[s >= LGRID[ki]] = 2; cat[t & (s < LGRID[ko])] = 3
        rgb = np.ones(g.shape + (3,))
        ci = g.image(cat, fill=0.0)
        for v, col in [(0, C_BG), (1, C_OUTER), (2, C_INNER), (3, C_MISS)]:
            rgb[(ci == v) & g.tank] = col
        rgb = np.stack([to_display(rgb[..., q], tank, flip) for q in range(3)], -1)
        axs[3, c].imshow(rgb, origin="lower", extent=ext)
        ti = to_display(g.image(t.astype(float)), tank, flip)
        axs[3, c].contour(ti, levels=[0.5], colors="k", linewidths=0.6, extent=ext, origin="lower")
        axs[3, c].set_title(f"$\\lambda_{{in}}$={LGRID[ki]:.2f}, $\\lambda_{{out}}$={LGRID[ko]:.2f}", fontsize=7.5, pad=2)
    for ax in axs.ravel():
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    for r, lab in enumerate(["photograph", "ground truth", "GREIT score $s_p$", "conformal sets"]):
        axs[r, 0].set_ylabel(lab, fontsize=9)
    fig.legend(handles=[Patch(color=C_INNER, label="inner set"), Patch(color=C_OUTER, label="outer set only"),
                        Patch(color=C_MISS, label="missed anomaly pixels"),
                        Patch(facecolor="w", edgecolor="k", label="true outline")],
               loc="lower center", ncol=4, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.045))
    out = os.path.join(res, "fig_kit_examples.png")
    fig.savefig(out, dpi=220, bbox_inches="tight", facecolor="w")
    print("saved", out)
    topology_figure(figs, info, res)
    validity_figure(figs, res)


def parse_flip(info, tank):
    return tuple(int(v) if v not in ("True", "False") else v == "True"
                 for v in info[tank]["flip"].strip("()").replace(" ", "").split(","))


def topology_figure(figs, info, res):
    """As fig_topology.png of Experiment 7, for the measurements of fig_kit_examples.png."""
    from matplotlib.colors import ListedColormap
    from matplotlib.lines import Line2D
    cols = [(1, 1, 1), (0.88, 0.88, 0.88), (0.60, 0.78, 0.95), (0.85, 0.55, 0.10), (0.75, 0.10, 0.10), (0.96, 0.66, 0.66)]
    n = len(SHOW)
    fig, axs = plt.subplots(2, n, figsize=(2.05 * n, 4.7))
    for c, (tank, f, title) in enumerate(SHOW):
        F = figs[tank]; g = F["grid"]; j = F["files"].index(f); flip = parse_flip(info, tank)
        ki, ko = F["sets"][0.10]; lin, lout = LGRID[ki], LGRID[ko]
        img = g.image(F["Sr"][:, j], fill=0.0); Tm = g.image(F["Tr"][:, j], fill=False).astype(bool)
        pr = tp.persistence0(img, g.tank)
        ax = axs[0, c]
        ax.plot([0, 1], [0, 1], color="0.6", lw=0.8)
        ax.scatter(pr[:, 1], pr[:, 0], s=14, color="#1f4e9c", zorder=3)
        ax.axhline(lin, color="#14408f", lw=1, ls="--"); ax.axhline(lout, color="#7fb0e6", lw=1, ls="--")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.03); ax.set_aspect("equal")
        ax.set_xlabel("death level", fontsize=8)
        if c == 0:
            ax.set_ylabel("birth level", fontsize=8)
        ax.tick_params(labelsize=7); ax.set_title(title, fontsize=8.5, fontweight="bold")
        S = (img >= lout) & g.tank
        sl, ns = tp.label(S, min_size=1); tl, nt = tp.label(Tm)
        m = np.where(g.tank, 1, 0)
        for cc in range(1, ns + 1):
            m[sl == cc] = 2 if Tm[sl == cc].any() else 3
        for o in range(1, nt + 1):
            if not S[tl == o].any():
                m[tl == o] = 4
            else:
                m[(tl == o) & ~S] = 5
        m[Tm & (tl == 0) & ~S] = 5
        rgb = np.zeros(m.shape + (3,))
        for v, col in enumerate(cols):
            rgb[m == v] = col
        rgb = np.stack([to_display(rgb[..., q], tank, flip) for q in range(3)], -1)
        e = g.extent; ext = [e[2], e[3], e[0], e[1]] if tank == "head" else e
        ax = axs[1, c]; ax.imshow(rgb, origin="lower", extent=ext, interpolation="nearest")
        ax.contour(to_display(Tm.astype(float), tank, flip), levels=[0.5], colors="k", linewidths=0.6,
                   extent=ext, origin="lower")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        o = tp.object_stats(S, Tm)
        ax.set_title(f"$\\beta_0$={o['n_comp']}, targets found {o['n_hit']}/{o['n_true']}", fontsize=7.5)
    fig.legend(handles=[Line2D([], [], color="#14408f", ls="--", label=r"$\lambda_{in}$ (inner set)"),
                        Line2D([], [], color="#7fb0e6", ls="--", label=r"$\lambda_{out}$ (outer set)"),
                        Patch(facecolor=cols[2], label="outer-set component on a target"),
                        Patch(facecolor=cols[3], label="spurious component"),
                        Patch(facecolor=cols[5], label="uncovered part of a found target"),
                        Patch(facecolor=cols[4], label="target missed entirely"),
                        Patch(facecolor="white", edgecolor="k", label="true target outline")],
               loc="lower center", ncol=4, frameon=False, fontsize=7.5)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.95, bottom=0.15, wspace=0.3, hspace=0.32)
    out = os.path.join(res, "fig_kit_topology.png")
    fig.savefig(out, dpi=250, facecolor="w")
    print("saved", out)


def validity_figure(figs, res):
    """Realised risks versus the target alpha (as fig. exp1_validity), per tank."""
    names = {"cyl": "agar cylinder", "chest": "agar chest", "head": "head"}
    colors = {"cyl": "#1b7837", "chest": "#2166ac", "head": "#b2182b"}
    fig, axs = plt.subplots(1, 2, figsize=(8.2, 3.4))
    for p, (key, lab) in enumerate([("in", "spurious area of the inner set"), ("out", "missed fraction of the outer set")]):
        ax = axs[p]
        for t in ("cyl", "chest", "head"):
            if t not in figs or "validity" not in figs[t]:
                continue
            v = figs[t]["validity"]
            ax.plot(v["alpha"], v["sim_" + key], ls="--", marker="o", ms=3, color=colors[t], lw=1.2,
                    label=f"{names[t]}, simulations")
            ax.plot(v["alpha"], v["real_" + key], ls="-", marker="s", ms=3, color=colors[t], lw=1.2,
                    label=f"{names[t]}, real")
        ax.plot([0, 0.3], [0, 0.3], color="k", lw=0.8, ls=":", label="target $\\alpha$")
        ax.set_xlim(0, 0.31); ax.set_ylim(0, 0.65)
        ax.set_xlabel("target $\\alpha$", fontsize=9); ax.set_ylabel("realised " + lab, fontsize=9)
        ax.tick_params(labelsize=8); ax.grid(alpha=0.3)
    h, l = axs[1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=7.5, frameon=False)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.97, bottom=0.30, wspace=0.28)
    out = os.path.join(res, "fig_kit_validity.png")
    fig.savefig(out, dpi=250, facecolor="w")
    print("saved", out)


if __name__ == "__main__":
    main()
