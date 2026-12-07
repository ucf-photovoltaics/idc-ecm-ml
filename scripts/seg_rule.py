"""Colour rule: a class map for every sensor, with no training at all.

This is (a) the classical-thresholding baseline for the segmentation, and (b) the "bootstrap"
labels that DINOv2 learns from in seg_learn.py, the same recipe as the PI's DINOv2 example.

What it does to one exposed sensor picture, in plain words
----------------------------------------------------------
1. Where the fingers are. The fingers run left to right, so the rows go finger, gap, finger, gap,
   ... with a fixed repeat (about 28 px = 400 um). We fit that repeat (its length and where it
   starts; fingers and gaps are equally wide, W = G = 200 um) to the rows that still look clean, then let it slide up
   or down by at most 4 px, in blocks of 64 columns, because the stripes drift a little across
   a wide comb. A 2 px band at every finger edge is left out of the counts, because the edge
   is a blur of finger and board.
2. Clean colours. From the pristine template of the same board type and sensor: the median
   colour of its fingers and of its gaps. The scanner can shift colours a little between scans,
   so the clean colours may move up to 10 colour units towards this scan's own clean-looking pixels.
3. Pixel rule (as in the PI's example): a gap pixel far from the clean gap colour is "deposit in
   gap"; a finger pixel far from the clean finger colour is "corroded finger". "Far" means further
   than 99% of the template's own pixels are, but never below 10 or above 25 colour units
   (CIELAB colour difference; about 2 units is the smallest difference a person can see).
4. Dendrite bridges. A thin dendrite crossing a gap is only a little darker than the gap, so step 3
   misses it. For every gap we average its colour over the gap's height, column by column, and
   compare each column with the same gap 20 px either side. A column that stands out by more than
   5 noise-widths (and at least 3 colour units) marks deposit across that gap. Random grain
   averages away over the gap height; a bridge does not.

5. Specks. Small spots on a finger (pale corrosion specks on gold, dark spots on copper) or in a gap
   are found by comparing each pixel with the median colour of its own stripe 15 px to either side;
   the cut-off is set so only 0.1% of the clean template's pixels would pass (and at least 8 units).
   Gold boards (types 7, 10) leave a 4 px band at each finger edge out, so their bright rims do not count.

Outputs:
  build/seg/rule/<picture>.png   the class map (pixel values 0-4, see seg_common.py)
  build/seg/rule.json            per picture: share of gap called deposit, share of finger called
                                 corroded, share of columns with a bridge, and the stripe fit;
                                 per template: clean colours and cut-offs
"""
import json
import os
import shutil
import sys
import time
import warnings

import cv2
import numpy as np
from scipy.ndimage import median_filter

from crop_sensors import crop_sensors
from make_tensors import SENSORS
from seg_common import (CORRODED, DEPOSIT, FINGER, OUTSIDE, SUBSTRATE, picture_id, rule_size,
                        shrink, template_id)

OUT_DIR = "build/seg/rule"
SUMMARY = "build/seg/rule.json"

# The interdigitated part of each comb (top, bottom, left, right) as fractions of the sensor crop,
# measured once on the type-1 templates (all board types share the layout), then shrunk a little
# (SHRINK_Y of the height, SHRINK_X of the box width on each side) so finger ends and bus bars stay out.
COMB = {"U1": (0.161, 0.840, 0.082, 0.935), "U2": (0.085, 0.937, 0.112, 0.851),
        "U3": (0.079, 0.934, 0.273, 0.831), "U4": (0.072, 0.927, 0.360, 0.779)}
SHRINK_Y, SHRINK_X = 0.015, 0.05
REPEAT = 27.9                 # finger + gap repeat in pixels at RULE_SCALE (measured on the templates)
SHARE_MIN = SHARE_MAX = 0.50       # finger share of each repeat: every board is W = G = 200 um, so fingers and gaps are
                                    # equally wide; only the repeat length and where it starts are fitted
# Which of the two clean colours is the metal, per board type (checked by eye where the fingers join the bus bar):
#   1, 4  copper fingers: redder than the yellow (1) or green (4) board
#   10    ENEPIG fingers look brown-gold with bright rims, the board between them dark green: the redder one
#   7     ENEPIG fingers look dark brown against a light yellow board: flat gold reflects the scanner lamp
#         away from the sensor, so it looks dark; its rounded edges scatter light back and look bright
METAL_IS = {1: "redder", 4: "redder", 7: "darker", 10: "redder"}
EDGE_BAND = 2                 # px left out at each finger edge (copper boards)
GOLD_EDGE_BAND = 4            # gold (ENEPIG) boards: their bright finger rims are wider than the blur
SPOT_WINDOW = 31              # px along a finger (or gap) used as "its own colour" for the spot detector
SPOT_PERCENTILE, SPOT_MIN = 99.9, 8.0
BLOCK, MAX_SLIDE = 64, 4.0    # local stripe correction: block width and largest slide, px
PERCENTILE, CUT_MIN, CUT_MAX = 99.0, 10.0, 40.0
MAX_COLOUR_SHIFT = 10.0       # how far a scan's own clean colour may move from the template's
BRIDGE_WINDOW, BRIDGE_SIGMA, BRIDGE_MIN = 41, 5.0, 3.0


def lab(bgr):
    """Colours in CIELAB (L = lightness 0-100, a = green-red, b = blue-yellow), where distance = visible difference."""
    L = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    return L * np.array([100 / 255, 1, 1], np.float32) - np.array([0, 128, 128], np.float32)


def comb_box(sensor, shape):
    """(top, bottom, left, right) of the counted comb area, in pixels."""
    h, w = shape[:2]
    t, b, l, r = COMB[sensor]
    bw = r - l
    return (int((t + SHRINK_Y) * h), int((b - SHRINK_Y) * h),
            int((l + SHRINK_X * bw) * w), int((r - SHRINK_X * bw) * w))


def line_distance(L, finger, gap):
    """Distance of every colour from the straight line between the clean gap and clean finger colour
    (a blur of clean finger and clean board is still clean), and where along the line it sits
    (0 = gap colour, 1 = finger colour)."""
    d = finger - gap
    t = ((L - gap) @ d) / float(d @ d)
    closest = gap + np.clip(t, 0, 1)[..., None] * d
    return np.linalg.norm(L - closest, axis=-1), t


def fit_stripes(fingerness, box):
    """Rows that are fingers. `fingerness` is 0 (gap colour) .. 1 (finger colour), NaN where damaged.

    Returns (finger mask, fit) with fit = repeat length, start, finger share, and the slide per column.
    """
    top, bot, left, right = box
    h, w = fingerness.shape
    y = np.arange(top, bot, dtype=np.float64)

    def best(profile, repeats, n_starts, shares, slides=(0.0,)):
        ok = ~np.isnan(profile)
        yy, pp = y[ok], profile[ok]
        found = None
        for P in repeats:
            for i in range(n_starts):
                start = P * i / n_starts
                for slide in slides:
                    pos = ((yy - start - slide) % P) / P
                    for share in shares:
                        f = pos < share
                        if f.all() or (~f).all():
                            continue
                        score = pp[f].mean() - pp[~f].mean()   # finger rows should look more finger-like
                        if found is None or score > found[0]:
                            found = (score, P, start, share, slide)
        return found

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # all-NaN rows in very damaged sensors
        profile = np.nanmedian(fingerness[top:bot, left:right], axis=1)
        _, P, start, share, _ = best(profile, np.linspace(0.96 * REPEAT, 1.04 * REPEAT, 41), 28, np.linspace(SHARE_MIN, SHARE_MAX, 1))
        _, P, start, share, _ = best(profile, np.linspace(P - 0.1, P + 0.1, 11), 56,
                                     [share])
        edges = list(range(left, right, BLOCK)) + [right]
        slides, centres = [], []
        for a, b in zip(edges[:-1], edges[1:]):
            found = best(np.nanmedian(fingerness[top:bot, a:b], axis=1), [P], 1, [share],
                         np.arange(-MAX_SLIDE, MAX_SLIDE + 0.01, 0.5) + start)
            slides.append(found[4] - start if found else 0.0)
            centres.append(0.5 * (a + b))
    slides = np.array(slides)
    if len(slides) >= 3:                     # a block may not disagree with both neighbours
        slides = np.array([slides[0]] + [np.median(slides[i - 1:i + 2]) for i in range(1, len(slides) - 1)] + [slides[-1]])
    slide = np.interp(np.arange(left, right), centres, slides)
    finger = np.zeros((h, w), bool)
    pos = ((y[:, None] - start - slide[None, :]) % P) / P
    finger[top:bot, left:right] = pos < share
    return finger, {"repeat": float(P), "start": float(start), "finger_share": float(share), "slide": slide}


def edge_band(finger, band=EDGE_BAND):
    """Pixels within `band` rows of a finger/gap boundary."""
    out = np.zeros_like(finger)
    for k in range(1, band + 1):
        out |= (np.roll(finger, k, axis=0) != finger) | (np.roll(finger, -k, axis=0) != finger)
    return out


def spot_contrast(L):
    """How different each pixel is from its own stripe a little to the left and right: the colour
    distance to the median of SPOT_WINDOW px along the row. Small specks and spots stand out;
    an evenly coloured finger or gap (clean or uniformly stained) does not."""
    from scipy.ndimage import median_filter
    local = np.stack([median_filter(L[..., c], size=(1, SPOT_WINDOW), mode="nearest") for c in range(3)], -1)
    return np.linalg.norm(L - local, axis=-1)


def stripes(L, box, ref):
    """Finger rows, edge band and fit. Each pixel's 'finger-likeness' is where its colour sits between
    the clean board (0) and clean finger (1) colours; pixels unlike both (damage, bright gold rims) are
    left out of the fit."""
    distance, along = line_distance(L, ref["finger"], ref["gap"])
    fingerness = np.where(distance > ref["line_cut"], np.nan, np.clip(along, 0, 1))
    finger, fit = fit_stripes(fingerness, box)
    return finger, edge_band(finger, ref.get("edge_band", EDGE_BAND)), fit


def counted(shape, box):
    top, bot, left, right = box
    inside = np.zeros(shape[:2], bool)
    inside[top:bot, left:right] = True
    return inside


def template_reference(tpl_bgr, sensor, board_type):
    """Clean finger and gap colours of one pristine template, and the cut-offs for 'far'."""
    L = lab(tpl_bgr)
    box = comb_box(sensor, L.shape)
    top, bot, left, right = box
    pixels = L[top:bot, left:right].reshape(-1, 3).astype(np.float32)
    # Three colour groups: metal, board, and usually a small third one (bright gold rims or edge blur).
    cv2.setRNGSeed(5937)                                        # same answer every run
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.1)
    _, labels, centres = cv2.kmeans(pixels, 3, None, crit, 5, cv2.KMEANS_PP_CENTERS)
    if METAL_IS[board_type] == "redder":
        k = int(np.argmax(centres[:, 1]))                       # higher a* = redder
    else:
        k = int(np.argmin(centres[:, 0]))                       # lower L = darker
    sizes = np.bincount(labels.ravel(), minlength=3)
    sizes[k] = -1
    g = int(np.argmax(sizes))                                   # board = the biggest of the other two groups
    first = {"finger": centres[k], "gap": centres[g], "edge_band": GOLD_EDGE_BAND if board_type in (7, 10) else EDGE_BAND}
    dist, _ = line_distance(L[top:bot, left:right], first["finger"], first["gap"])
    first["line_cut"] = max(float(np.percentile(dist, PERCENTILE)), 6.0)
    finger, edge, _ = stripes(L, box, first)
    use = counted(L.shape, box) & ~edge
    ref = {"line_cut": first["line_cut"], "edge_band": first["edge_band"]}
    spots = spot_contrast(L)
    for name, mask in (("finger", use & finger), ("gap", use & ~finger)):
        ref[name] = np.median(L[mask], 0)
        spread = np.linalg.norm(L[mask] - ref[name], axis=1)
        ref[name + "_cut"] = float(np.clip(np.percentile(spread, PERCENTILE), CUT_MIN, CUT_MAX))
        ref[name + "_spot_cut"] = max(float(np.percentile(spots[mask], SPOT_PERCENTILE)), SPOT_MIN)
    return ref


def bridges(L, box, fit, finger_share, band=EDGE_BAND):
    """Gap pixels in columns where the gap, averaged over its height, differs from its neighbours."""
    top, bot, left, right = box
    P, start, slide = fit["repeat"], fit["start"], fit["slide"]
    y = np.arange(top, bot, dtype=np.float64)[:, None]
    u = (y - start - slide[None, :]) / P
    k = np.floor(u).astype(int)
    pos = u - k
    b = band / P
    interior = (pos > finger_share + b) & (pos < 1 - b)        # gap rows, away from the edges
    k -= k.min()
    nk, ncol = int(k.max()) + 1, right - left
    sub = L[top:bot, left:right]
    idx = (k * ncol + np.arange(ncol)[None, :])[interior]
    n = np.bincount(idx, minlength=nk * ncol).reshape(nk, ncol)
    mean = np.stack([np.bincount(idx, weights=sub[..., c][interior], minlength=nk * ncol).reshape(nk, ncol)
                     for c in range(3)], -1) / np.maximum(n, 1)[..., None]
    around = np.stack([median_filter(mean[..., c], size=(1, BRIDGE_WINDOW), mode="nearest") for c in range(3)], -1)
    differ = np.linalg.norm(mean - around, axis=-1)
    good = n >= 3
    middle = np.median(differ[good])
    noise = np.median(np.abs(differ[good] - middle)) * 1.4826
    cut = max(middle + BRIDGE_SIGMA * noise, BRIDGE_MIN)
    hit = good & (differ > cut)
    out = np.zeros(L.shape[:2], bool)
    out[top:bot, left:right] = interior & hit[k, np.arange(ncol)[None, :]]
    return out, float(cut)


def classify(exp_bgr, sensor, ref):
    """Class map (0-4) of one exposed sensor picture, and its numbers."""
    L = lab(exp_bgr)
    box = comb_box(sensor, L.shape)
    finger, edge, fit = stripes(L, box, ref)
    inside = counted(L.shape, box)
    use = inside & ~edge
    clean = {}
    for name, mask in (("finger", use & finger), ("gap", use & ~finger)):
        near = np.linalg.norm(L[mask] - ref[name], axis=1) < ref[name + "_cut"]
        own = np.median(L[mask][near], 0) if near.mean() > 0.2 else ref[name]
        step = own - ref[name]
        size = float(np.linalg.norm(step))
        clean[name] = ref[name] + (step * min(1.0, MAX_COLOUR_SHIFT / size) if size > 0 else 0)
    far_gap = np.linalg.norm(L - clean["gap"], axis=2) > ref["gap_cut"]
    far_finger = np.linalg.norm(L - clean["finger"], axis=2) > ref["finger_cut"]
    cls = np.full(L.shape[:2], OUTSIDE, np.uint8)
    cls[inside & ~finger] = SUBSTRATE
    cls[inside & finger] = FINGER
    cls[use & ~finger & far_gap] = DEPOSIT
    cls[use & finger & far_finger] = CORRODED
    bridge, bridge_cut = bridges(L, box, fit, fit["finger_share"], ref.get("edge_band", EDGE_BAND))
    cls[bridge] = DEPOSIT
    spots = spot_contrast(L)                                    # small specks on fingers and in gaps
    cls[use & finger & (spots > ref["finger_spot_cut"])] = CORRODED
    cls[use & ~finger & (spots > ref["gap_spot_cut"])] = DEPOSIT
    top, bot, left, right = box
    numbers = {"deposit": float(np.sum((cls == DEPOSIT) & use) / np.sum(use & ~finger)),
               "corroded": float(np.sum((cls == CORRODED) & use) / np.sum(use & finger)),
               "bridge_columns": float(bridge[top:bot, left:right].any(0).mean()),
               "bridge_cut": bridge_cut, "repeat": fit["repeat"], "finger_share": fit["finger_share"],
               "colour_shift": {k: float(np.linalg.norm(clean[k] - ref[k])) for k in clean}}
    return cls, numbers


def run(samples, out_dir=OUT_DIR, repo_root="."):
    """Class maps for every exposed sensor picture. Returns the summary dict."""
    tmp = out_dir + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    refs, templates = {}, {}
    for board_type, path in sorted({(s["board_type"], s["pristine_path"]) for s in samples}):
        crops, _ = crop_sensors(os.path.join(repo_root, path), board_type)
        for sensor in SENSORS:
            refs[board_type, sensor] = template_reference(shrink(crops[sensor], rule_size(sensor)), sensor, board_type)
            r = refs[board_type, sensor]
            templates[template_id(board_type, sensor)] = {
                "clean_finger_lab": [round(float(v), 2) for v in r["finger"]],
                "clean_gap_lab": [round(float(v), 2) for v in r["gap"]],
                "finger_cut": r["finger_cut"], "gap_cut": r["gap_cut"]}
    by_scan = {}
    for s in samples:
        by_scan.setdefault((s["exposed_path"], s["board_type"]), set()).add((s["board_id"], s["sensor"]))
    pictures, start = {}, time.time()
    for n, ((path, board_type), sensors) in enumerate(sorted(by_scan.items()), 1):
        crops, _ = crop_sensors(os.path.join(repo_root, path), board_type)
        for board_id, sensor in sorted(sensors):
            pid = picture_id(board_id, sensor)
            cls, numbers = classify(shrink(crops[sensor], rule_size(sensor)), sensor, refs[board_type, sensor])
            cv2.imwrite(os.path.join(tmp, pid + ".png"), cls)
            pictures[pid] = dict(numbers, board_id=board_id, sensor=sensor, board_type=board_type, scan=path)
        if n % 10 == 0 or n == len(by_scan):
            print(f"  {n}/{len(by_scan)} scans ({time.time() - start:.0f} s)", flush=True)
    shutil.rmtree(out_dir, ignore_errors=True)
    os.replace(tmp, out_dir)
    return {"templates": templates, "pictures": pictures}


def main():
    import duckdb
    from samples import load_samples
    con = duckdb.connect("build/idc.duckdb", read_only=True)
    samples = load_samples(con)
    print(f"colour rule: class maps for {len({(s['board_id'], s['sensor']) for s in samples})} sensors ...", flush=True)
    summary = run(samples)
    os.makedirs(os.path.dirname(SUMMARY), exist_ok=True)
    with open(SUMMARY + ".tmp", "w") as f:
        json.dump(summary, f, indent=1)
    os.replace(SUMMARY + ".tmp", SUMMARY)
    d = np.array([p["deposit"] for p in summary["pictures"].values()])
    c = np.array([p["corroded"] for p in summary["pictures"].values()])
    print(f"wrote {OUT_DIR}/ and {SUMMARY}: median deposit {100 * np.median(d):.1f}% of gap, "
          f"median corroded {100 * np.median(c):.1f}% of finger")


if __name__ == "__main__":
    sys.exit(main())
