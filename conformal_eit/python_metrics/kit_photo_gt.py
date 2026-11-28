"""Ground-truth outlines for the KIT4/KIT5 phantoms, extracted from the photographs
of the dataset (Hamilton et al., Zenodo 10.5281/zenodo.24120439).

The tank interior is found as the large dark (agar tanks) or bright (head tank)
region in the photo; its extent is mapped onto the normalised mesh coordinates
(tank centred, largest radius 1). Agar targets are the bright regions inside the
tank; white agar is resistive and pink agar conductive. In the head tank the
target is the black cylinder; only its centre is taken from the photo, its
radius is the nominal one (3.0 or 4.0 cm).

Output: one .npz per phantom with polygons (list of Nx2 arrays, normalised
coordinates) and the relative conductivity change of each target.
"""
import argparse, os, json
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage import measure, morphology, color
import warnings
warnings.filterwarnings('ignore', category=FutureWarning)

BG = {"cyl": 1.35, "chest": 1.35, "head": 4.00}          # background, mS/cm
# Inner-wall extremes (left, right, top, bottom) in photo pixels, read off zoomed crops
# of each photograph (electrode line / rim edge). They map the photo onto the mesh
# bounding box; uncertainty about 3 pixels (1% of the tank width).
LANDMARKS = {
    "1o1_AgarCylinderPhantom_2Incs": (64, 505, 72, 543),
    "2o1_AgarChestPhantom_Inc_all": (50, 672, 48, 556),
    "2o2_AgarChestPhantom_Inc_missingPiece": (52, 668, 51, 554),
    "2o3_AgarChestPhantom_Inc_highCondPiece": (54, 668, 48, 545),
    "head_1891": (148, 1752, 245, 1310),        # photos 1891 x 1570 (Back, Front)
    "head_2520": (150, 2330, 205, 1590),        # photos 2520 x 1871 (Middle); 3o12 is the same view at 402 x 298
}
HEAD_R = {"SmallInc": 1.5, "LargeInc": 2.0}                  # cm. The data-tracking sheet lists "radius = 3.0/4.0 cm",
# but the targets measured in the photographs are 3.2-4.0 cm across, so these are diameters.


def largest(mask):
    lab, n = ndi.label(mask)
    if n == 0:
        return mask
    s = ndi.sum(mask, lab, range(1, n + 1))
    return lab == (1 + int(np.argmax(s)))


def to_norm(rc, box, mesh_box, centre, scale, swap=False):
    """photo (row, col) -> normalised mesh (x, y), by matching bounding boxes."""
    r0, r1, c0, c1 = box
    u = (rc[:, 1] - c0) / (c1 - c0)            # 0..1 left->right
    v = (r1 - rc[:, 0]) / (r1 - r0)            # 0..1 bottom->top
    (xa, xb), (ya, yb) = mesh_box
    if swap:                                    # photo horizontal = mesh y
        x = xa + v * (xb - xa); y = ya + u * (yb - ya)
    else:
        x = xa + u * (xb - xa); y = ya + v * (yb - ya)
    return (np.c_[x, y] - centre) / scale


def agar(photo, kind, mesh_box, centre, scale):
    im = np.asarray(Image.open(photo).convert("RGB")).astype(float) / 255
    hsv = color.rgb2hsv(im)
    dark = hsv[..., 2] < 0.25
    h, w = dark.shape
    # tank interior = dark region around the image centre, with the targets filled in
    inner = ndi.binary_fill_holes(morphology.binary_opening(dark, morphology.disk(3)))
    lab, _ = ndi.label(inner)
    inner = lab == lab[h // 2, w // 2]
    inner = morphology.binary_erosion(inner, morphology.disk(2))
    l, r, t, b = LANDMARKS[os.path.splitext(os.path.basename(photo))[0]]
    box = (t, b, l, r)
    bright = (hsv[..., 2] > 0.55) & ndi.binary_fill_holes(inner)
    bright = morphology.binary_opening(bright, morphology.disk(4))
    bright = ndi.binary_fill_holes(morphology.binary_closing(bright, morphology.disk(3)))
    sat, hue = hsv[..., 1], hsv[..., 0]
    pinkpx = bright & (sat > 0.07) & (hue > 0.75) & (hue < 0.97)
    classes = {"pink": morphology.binary_opening(pinkpx, morphology.disk(3)),
               "white": morphology.binary_opening(bright & ~pinkpx, morphology.disk(3))}
    if kind == "cyl":                          # both cylinder targets look alike
        classes = {"agar": bright}
    targets = []
    for cls, msk in classes.items():
        lab, n = ndi.label(ndi.binary_fill_holes(msk))
        for k in range(1, n + 1):
            m = lab == k
            if m.sum() < 0.002 * inner.sum():
                continue
            cont = max(measure.find_contours(np.pad(m, 1).astype(float), 0.5), key=len) - 1
            poly = to_norm(cont, box, mesh_box, centre, scale)
            targets.append(dict(poly=poly, area_px=int(m.sum()), cls=cls, mask=m))
    return targets, box, inner


def head(photo, scale):
    """Centre of the black target cylinder, in photo-normalised coordinates:
    u along the photo's horizontal axis (mapped to the mesh y extent at the rim),
    v along its vertical axis, upwards (mapped to the mesh x extent)."""
    from PIL import ImageOps
    im = np.asarray(ImageOps.exif_transpose(Image.open(photo)).convert("RGB")).astype(float) / 255
    h, w, _ = im.shape
    key = "head_1891" if w == 1891 else "head_2520"
    l, r, t, b = LANDMARKS[key]
    if w == 402:
        f = 402 / 2520; l, r, t, b = (x * f for x in (l, r, t, b))
    hsv = color.rgb2hsv(im)
    dark = (hsv[..., 2] < 0.22)
    dark[: int(t), :] = False; dark[int(b):, :] = False; dark[:, : int(l)] = False; dark[:, int(r):] = False
    k = max(1, int(round(w / 400)))
    dark = morphology.binary_opening(dark, morphology.disk(2 * k))
    lab, n = ndi.label(ndi.binary_fill_holes(morphology.binary_closing(dark, morphology.disk(3 * k))))
    best, bs = None, 0
    for j in range(1, n + 1):
        m = lab == j; a = m.sum()
        rr, cc = np.where(m)
        circ = a / (np.pi * (max(np.ptp(rr), np.ptp(cc)) / 2 + 1) ** 2)
        if a > bs and circ > 0.5:
            best, bs = m, a
    # the white suspension screw marks the cylinder axis; the black top face is
    # partly hidden by the rod, so its centroid would be biased
    rr, cc = np.where(best); cy, cx = rr.mean(), cc.mean()
    near = ndi.binary_erosion(ndi.binary_fill_holes(best), iterations=2 * k)
    white = near & (hsv[..., 2] > 0.75) & (hsv[..., 1] < 0.3)
    lab, n = ndi.label(white)
    if n:
        cand = []
        for j in range(1, n + 1):
            r2, c2 = np.where(lab == j)
            if 3 * k * k <= len(r2) <= 0.2 * best.sum():
                cand.append((np.hypot(r2.mean() - cy, c2.mean() - cx), r2.mean(), c2.mean()))
        if cand:
            _, cy, cx = min(cand)
    u = (cx - l) / (r - l); v = (b - cy) / (b - t)
    # rim extents of the head mesh (cm), normalised; photo horizontal = mesh y
    ymin, ymax, xmin, xmax = -9.398, 9.371, -6.550, 6.535
    hx = (ymin + u * (ymax - ymin)) / scale     # along mesh y
    hy = (xmin + v * (xmax - xmin)) / scale     # along mesh x
    yy, xx = np.ogrid[:h, :w]
    marker = (yy - cy) ** 2 + (xx - cx) ** 2 <= (3 * k) ** 2
    return np.array([hx, hy]), best | marker, (t, b, l, r)


def overlay(photo, targets, box, out):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    im = np.asarray(Image.open(photo).convert("RGB"))
    fig, ax = plt.subplots(figsize=(5, 4.2)); ax.imshow(im)
    r0, r1, c0, c1 = box
    ax.plot([c0, c1, c1, c0, c0], [r0, r0, r1, r1, r0], "y-", lw=1)
    for x in targets:
        cs = measure.find_contours(x["mask"].astype(float), 0.5)
        for c in cs:
            ax.plot(c[:, 1], c[:, 0], "r-" if x["cls"] == "pink" else "c-", lw=1.2)
    ax.axis("off"); fig.savefig(out, dpi=90, bbox_inches="tight"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    here = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    ap.add_argument("--raw", default=os.path.join(here, "data", "kit_download"), help="unzipped KIT archives")
    ap.add_argument("--out", default=os.path.join(here, "data", "kit_gt"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    import scipy.io as sio
    res = {}
    for tank, sub, mfile in [("cyl", "AgarCylinderPhantom", "mesh_AgarCylinderPhantom_2D_forward_2815.mat"),
                             ("chest", "AgarChestPhantom", "mesh_AgarChestPhantom_2D_forward_4559.mat")]:
        m = sio.loadmat(os.path.join(a.raw, sub, "Data", mfile), squeeze_me=True, struct_as_record=False)["mesh"]
        nd = m.nodes
        mb = ((nd[:, 0].min(), nd[:, 0].max()), (nd[:, 1].min(), nd[:, 1].max()))
        c = np.array([(mb[0][0] + mb[0][1]) / 2, (mb[1][0] + mb[1][1]) / 2])
        sc = np.sqrt(((nd - c) ** 2).sum(1)).max()
        for ph in sorted(os.listdir(os.path.join(a.raw, sub, "Photos"))):
            if "NoInc" in ph:
                continue
            t, box, inner = agar(os.path.join(a.raw, sub, "Photos", ph), tank, mb, c, sc)
            if tank == "cyl":                  # tracking sheet: large 0.67, small 3.05 mS/cm
                big = int(np.argmax([x["area_px"] for x in t]))
                sig = [0.67 if k == big else 3.05 for k in range(len(t))]
            else:                              # white 0.61, pink 3.23 mS/cm
                sig = [3.23 if x["cls"] == "pink" else 0.61 for x in t]
            rel = [(sg - BG[tank]) / BG[tank] for sg in sig]
            res[ph] = [dict(cls=x["cls"], area_px=x["area_px"], sigma=sg, rel=round(r, 3)) for x, sg, r in zip(t, sig, rel)]
            np.savez(os.path.join(a.out, os.path.splitext(ph)[0] + ".npz"),
                     polys=np.array([x["poly"] for x in t] + [None], dtype=object)[:-1], rel=np.array(rel),
                     allow_pickle=True)
            overlay(os.path.join(a.raw, sub, "Photos", ph), t, box, os.path.join(a.out, "check_" + os.path.splitext(ph)[0] + ".png"))
    m = sio.loadmat(os.path.join(a.raw, "HeadPhantom", "Data", "mesh_HeadPhantom_3D_forward_41626.mat"),
                    squeeze_me=True, struct_as_record=False)["mesh"]
    nd = m.nodes; c = (nd[:, :2].max(0) + nd[:, :2].min(0)) / 2
    sc = np.sqrt(((nd[:, :2] - c) ** 2).sum(1)).max()
    for ph in sorted(os.listdir(os.path.join(a.raw, "HeadPhantom", "Photos"))):
        if "NoInc" in ph:
            continue
        cen, mask, box = head(os.path.join(a.raw, "HeadPhantom", "Photos", ph), sc)
        rad = HEAD_R["SmallInc" if "SmallInc" in ph else "LargeInc"] / sc
        rel = (4.70 - BG["head"]) / BG["head"]
        res[ph] = dict(centre=[round(float(x), 3) for x in cen], radius=round(rad, 3), rel=rel)
        np.savez(os.path.join(a.out, os.path.splitext(ph)[0] + ".npz"),
                 polys=np.array([np.array([cen, [rad, -1.0]])] + [None], dtype=object)[:-1], rel=np.array([rel]),
                 allow_pickle=True)
        overlay(os.path.join(a.raw, "HeadPhantom", "Photos", ph), [dict(mask=mask, cls="white")], box,
                os.path.join(a.out, "check_" + os.path.splitext(ph)[0] + ".png"))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
