"""Random phantom parameters for the simulated calibration sets of the KIT4/KIT5
tanks (Experiment 8). Written once to data/kit_phantoms_<tank>.csv, read by the
MATLAB script exp8_kit_real.m (which simulates the data) and by run_kit.py
(which computes the pixel ground truth), so both use exactly the same phantoms.

Agar tanks: 1-3 non-overlapping ellipses inside the tank, relative change
(sigma - background)/background uniform in [-0.7,-0.4] (resistive agar) or
[0.8,1.6] (conductive agar), with probability 1/2 each.
Head tank: one vertical cylinder of radius 1.5-2 cm (diameter 3-4 cm), relative change in [0.1,0.3].
Coordinates are normalised exactly as in kit_normalise_mesh.m.
"""
import argparse, os
import numpy as np
import scipy.io as sio
from matplotlib.path import Path

SUB = {"cyl": ("AgarCylinderPhantom", "mesh_AgarCylinderPhantom_2D_forward_2815.mat"),
       "chest": ("AgarChestPhantom", "mesh_AgarChestPhantom_2D_forward_4559.mat"),
       "head": ("HeadPhantom", "mesh_HeadPhantom_3D_forward_41626.mat")}
AGAR_AXES, REL_POS, REL_NEG, N_MAX = (0.12, 0.45), (0.8, 1.6), (-0.7, -0.4), 3
HEAD_R, HEAD_REL, PLANE = (1.5, 2.0), (0.10, 0.30), 0.0      # radius in cm


def tank_geometry(root, tank):
    sub, mf = SUB[tank]
    m = sio.loadmat(os.path.join(root, sub, "Data", mf), squeeze_me=True, struct_as_record=False)["mesh"]
    nd = m.nodes.astype(float)
    c = (nd[:, :2].max(0) + nd[:, :2].min(0)) / 2
    scale = np.sqrt(((nd[:, :2] - c) ** 2).sum(1)).max()
    nn = (nd.copy()); nn[:, :2] = (nd[:, :2] - c) / scale
    if nd.shape[1] == 3:
        nn[:, 2] = nd[:, 2] / scale
    b = nn[m.surfaceNodes.astype(int) - 1]
    if tank == "head":
        b = b[np.abs(b[:, 2] - PLANE / scale) < 0.05]
    b = b[np.argsort(np.arctan2(b[:, 1], b[:, 0])), :2]
    return b, scale


def ellipse_pts(c, ab, th, n=48):
    t = np.arange(n) / n * 2 * np.pi
    p = np.c_[ab[0] * np.cos(t), ab[1] * np.sin(t)]
    R = np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]])
    return p @ R + c


def sample(tank, outline, scale, n, seed):
    rng = np.random.default_rng(seed)
    path = Path(outline)
    rows = []
    for i in range(1, n + 1):
        if tank == "head":
            for _ in range(1000):
                r = rng.uniform(*HEAD_R) / scale
                c = rng.uniform(-1, 1, 2)
                ang = np.arange(48) / 48 * 2 * np.pi
                if path.contains_points(c + 1.1 * r * np.c_[np.cos(ang), np.sin(ang)]).all():
                    break
            rows.append([i, c[0], c[1], r, rng.uniform(*HEAD_REL)])
            continue
        k = rng.integers(1, N_MAX + 1)
        tg = []
        for _ in range(500):
            if len(tg) == k:
                break
            ab = rng.uniform(*AGAR_AXES, 2); th = np.pi * rng.uniform(); c = rng.uniform(-1, 1, 2)
            pts = ellipse_pts(c, ab, th)
            if not path.contains_points(c + (pts - c) * 1.08).all():
                continue
            ok = True
            for t in tg:
                q = ellipse_pts(t[:2], t[2:4] + 0.05, t[4])
                if Path(q).contains_points(pts).any() or Path(pts).contains_points(q).any():
                    ok = False; break
            if not ok:
                continue
            rel = rng.uniform(*REL_NEG) if rng.uniform() < 0.5 else rng.uniform(*REL_POS)
            tg.append(np.r_[c, ab, th, rel])
        for t in tg:
            rows.append([i, *t])
    return np.array(rows)


def main():
    ap = argparse.ArgumentParser()
    here = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    ap.add_argument("--raw", default=os.path.join(here, "data", "kit_download"), help="unzipped KIT archives")
    ap.add_argument("--out", default=os.path.join(here, "data"), help="folder for kit_phantoms_<tank>.csv")
    ap.add_argument("--n", type=int, default=400)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for j, tank in enumerate(["cyl", "chest", "head"]):
        b, sc = tank_geometry(a.raw, tank)
        P = sample(tank, b, sc, a.n, 2026 + 800 + 10 * j)
        hdr = "id,cx,cy,r,rel" if tank == "head" else "id,cx,cy,a,b,theta,rel"
        np.savetxt(os.path.join(a.out, f"kit_phantoms_{tank}.csv"), P, delimiter=",", header=hdr, comments="", fmt="%.10g")
        print(tank, "phantoms", len(np.unique(P[:, 0])), "targets", len(P), "scale", round(sc, 4))


if __name__ == "__main__":
    main()
