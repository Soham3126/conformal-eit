"""Topological and morphological descriptors of binary anomaly sets on the EIT
pixel grid, and 0-dimensional persistent homology of the reconstructed image.

Conventions (stated in the paper):
  * foreground connectivity: 8-neighbour; background (holes): 4-neighbour
  * components and holes with fewer than MIN_SIZE pixels are ignored when counting
  * a true object is an 8-connected component of the ground truth with >= MIN_SIZE pixels
"""
import numpy as np
from scipy import ndimage as ndi

MIN_SIZE = 3
S8 = np.ones((3, 3), bool)
S4 = ndi.generate_binary_structure(2, 1)


def label(img, structure=S8, min_size=MIN_SIZE):
    """Labels of components with >= min_size pixels (others set to 0); returns (lab, n)."""
    lab, n = ndi.label(img, structure=structure)
    if n == 0:
        return lab, 0
    sizes = np.bincount(lab.ravel())[1:]
    keep = np.zeros(n + 1, int); good = np.where(sizes >= min_size)[0] + 1
    keep[good] = np.arange(1, len(good) + 1)
    return keep[lab], len(good)


def betti(img):
    """beta0 = number of foreground components; beta1 = number of holes (background
    components not connected to the outside of the image)."""
    _, b0 = label(img, S8)
    bg = np.pad(~img, 1, constant_values=True)          # outside of the grid counts as background
    lab, n = ndi.label(bg, structure=S4)
    if n == 0:
        return b0, 0
    outer = lab[0, 0]
    sizes = np.bincount(lab.ravel())
    b1 = sum(1 for c in range(1, n + 1) if c != outer and sizes[c] >= MIN_SIZE)
    return b0, b1


def perimeter(img):
    """Number of pixel edges between foreground and background (4-neighbour)."""
    p = np.pad(img, 1).astype(int)
    return int(np.abs(np.diff(p, axis=0)).sum() + np.abs(np.diff(p, axis=1)).sum())


def object_stats(S, T):
    """Object-level comparison of a set S with the truth T (2D boolean images).
    Returns dict with counts of true objects, components, hits, misses, spurious and merged components."""
    tl, nt = label(T); sl, ns = label(S)
    hit = np.array([np.any(S[tl == j]) for j in range(1, nt + 1)], bool)
    spur = np.array([not np.any(T[sl == c]) for c in range(1, ns + 1)], bool)
    merged = sum(1 for c in range(1, ns + 1) if len(np.unique(tl[(sl == c) & (tl > 0)])) >= 2)
    return {"n_true": nt, "n_comp": ns, "n_hit": int(hit.sum()), "n_missed": int((~hit).sum()),
            "n_spurious": int(spur.sum()), "n_merged": merged}


def topo_scores(S, T):
    """All per-phantom topological / morphological numbers for one set."""
    b0, b1 = betti(S); t0, t1 = betti(T); o = object_stats(S, T)
    pS, pT = perimeter(S), perimeter(T)
    aS, aT = S.sum(), max(T.sum(), 1)
    return {"beta0": b0, "beta1": b1, "beta0_true": t0, "beta1_true": t1,
            "betti0_err": abs(b0 - t0), "betti1_err": abs(b1 - t1),
            "object_recall": o["n_hit"] / max(o["n_true"], 1),
            "missed_objects": o["n_missed"], "spurious_components": o["n_spurious"],
            "spurious_fraction": o["n_spurious"] / o["n_comp"] if o["n_comp"] else 0.0,
            "merged_components": o["n_merged"],
            "count_exact": float(b0 == t0),
            "perimeter_ratio": pS / max(pT, 1),
            "compactness": 4 * np.pi * aS / pS ** 2 if pS else np.nan,
            "compactness_true": 4 * np.pi * aT / pT ** 2 if pT else np.nan}


# ---------- 0-dimensional persistent homology of the superlevel filtration ----------
def persistence0(img, tank):
    """Births and deaths of 8-connected components of the superlevel sets {img >= t},
    restricted to the tank, by union-find (elder rule). The oldest component dies at 0.
    Returns an array of (birth, death) pairs sorted by persistence."""
    H, W = img.shape
    idx = np.flatnonzero(tank.ravel()); order = idx[np.argsort(-img.ravel()[idx], kind="stable")]
    parent = -np.ones(H * W, int); birth = np.zeros(H * W)
    def find(a):
        r = a
        while parent[r] != r:
            r = parent[r]
        while parent[a] != r:
            parent[a], a = r, parent[a]
        return r
    pairs = []
    flat = img.ravel()
    for p in order:
        parent[p] = p; birth[p] = flat[p]
        r, c = divmod(p, W)
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                rr, cc = r + dr, c + dc
                if 0 <= rr < H and 0 <= cc < W:
                    q = rr * W + cc
                    if parent[q] >= 0:
                        a, b = find(p), find(q)
                        if a != b:
                            young, old = (a, b) if birth[a] < birth[b] else (b, a)
                            if young != p or birth[young] > flat[p]:
                                pairs.append((birth[young], flat[p]))
                            parent[young] = old
    roots = {find(p) for p in order}
    pairs += [(birth[r], 0.0) for r in roots]
    pairs = np.array([pr for pr in pairs if pr[0] > pr[1]] or [(0.0, 0.0)])
    return pairs[np.argsort(-(pairs[:, 0] - pairs[:, 1]))]


def persistent_count(pairs, tau):
    """Number of components whose persistence (birth - death) is at least tau."""
    return int(np.sum(pairs[:, 0] - pairs[:, 1] >= tau))
