"""Teach DINOv2 the difference between electrode (finger) and substrate on CLEAN boards, then check
it on clean sensors it was not taught on. Pristine templates only; no exposed boards.

What this does, in plain words
------------------------------
1. Answer key: on each of the 16 pristine templates (board types 1, 4, 7, 10 x sensors U1-U4)
   the stripe-finder (seg_rule.py) marks which rows are finger and which are substrate. A thin
   band at every finger edge is left unmarked, because it is a blur of both.
2. DINOv2 (small, with registers, frozen) describes every 0.07 mm square with 384 numbers.
   A square gets the answer "finger" or "substrate" if at least 70% of it is that; mixed squares
   are not used.
3. Teaching: a small classifier (logistic regression: a weighted sum of the 384 numbers) learns
   finger vs substrate from the U1 and U2 templates of all four board types. DINOv2 itself is not
   changed.
4. Check: the classifier maps the U3 and U4 templates (for the pictures, its answer is averaged
   over about 0.5 mm along each finger, which straightens the edges; the scores use the raw answers), which it never saw, and is compared with
   the stripe-finder there. Then a rotation, so every sensor gets checked: each of U1-U4 in turn is
   left out and checked by a classifier taught on the other three. A harder check is also run:
   teach on three board types, check on the fourth (a board finish it has never seen).
5. Sharpening (for the maps): DINOv2 works in 0.07 mm squares, so on its own its edges are wavy.
   A second tiny classifier per board type combines DINOv2's answer for the square around each pixel
   with that pixel's own colour, so the edge lands where the colour changes. It is taught on the
   same templates as step 3 and scored per pixel on the ones it was not taught on.
6. For comparison, the same classifier is also taught on colour alone (the average colour of each
   square). On clean boards colour should already work; DINOv2 has to at least match it before it
   is worth using on damaged boards, where colours change.

Output (build/dino_teach_pristine/, which git ignores):
  answer_key.png   the stripe-finder's finger / substrate marks on all 16 templates (check these first)
  check_maps.png   U3 and U4 (never taught on): photo | answer key | DINOv2 learned
  check_maps_all.png  all 16 templates, each mapped by a classifier not taught on that sensor
  scores.json      agreement with the answer key: per sensor, per left-out board type, DINOv2 vs colour

Needs seg_common.py, seg_rule.py and dino_pristine.py next to it in scripts/.
Run (in WSL, from the repo folder):
  podman run --rm -v "$PWD":/work -w /work -e TORCH_HOME=/work/build/torch \\
      $(podman build -q .) uv run python scripts/dino_teach_pristine.py
"""
import json
import os
import sys
import time

import cv2
import numpy as np

from crop_sensors import crop_sensors
from dino_pristine import BOARD_TYPES, TEMPLATE, DINOv2, describe, work_picture
from make_tensors import SENSORS
from seg_common import rule_size, shrink
from seg_rule import comb_box, counted, lab, stripes, template_reference

OUT = "build/dino_teach_pristine"
MODEL = "dinov2_vits14_reg"
TEACH, CHECK = ("U1", "U2"), ("U3", "U4")
PURE = 0.7
C_CHOICES = (0.01, 0.1, 1.0)
MAX_PER_CLASS = 3000           # squares per class per template used for teaching
SEED = 5937
COLOURS = np.array([[40, 40, 40], [240, 180, 50], [128, 128, 128]], np.uint8)   # substrate, finger, not marked


def answer_key(bgr, sensor, board_type):
    """Per pixel at the rule grid: 1 = finger, 0 = substrate, 2 = not marked (edge band or outside the comb)."""
    ref = template_reference(bgr, sensor, board_type)
    L = lab(bgr)
    box = comb_box(sensor, L.shape)
    finger, edge, _ = stripes(L, box, ref)
    key = np.full(L.shape[:2], 2, np.uint8)
    use = counted(L.shape, box) & ~edge
    key[use & finger] = 1
    key[use & ~finger] = 0
    return key, box


def square_answers(key, rows, cols):
    """One answer per DINOv2 square: 1 finger, 0 substrate, -1 mixed or not marked."""
    f = cv2.resize((key == 1).astype(np.float32), (cols, rows), interpolation=cv2.INTER_AREA)
    s = cv2.resize((key == 0).astype(np.float32), (cols, rows), interpolation=cv2.INTER_AREA)
    ans = np.full((rows, cols), -1, int)
    ans[f >= PURE] = 1
    ans[s >= PURE] = 0
    return ans


def square_colours(rgb, rows, cols, patch):
    """Average CIELAB colour of every square (the colour-only comparison)."""
    L = lab(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return L[:rows * patch, :cols * patch].reshape(rows, patch, cols, patch, 3).mean((1, 3))


def classifier(C):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=3000))


def scores(truth, guess):
    f, s = truth == 1, truth == 0
    fr = float(np.mean(guess[f] == 1)) if f.any() else None
    sr = float(np.mean(guess[s] == 0)) if s.any() else None
    both = [v for v in (fr, sr) if v is not None]
    return {"finger_squares_right": fr, "substrate_squares_right": sr,
            "balanced": float(np.mean(both)) if both else None, "n_squares": int(f.sum() + s.sum())}


def teach(items, kind, names, C=None):
    """Fit on the listed templates (at most MAX_PER_CLASS squares per class per template). Unless C is
    given, the setting C is picked by leaving out one taught template at a time."""
    rng = np.random.default_rng(SEED)
    X, y, g = [], [], []
    for i, n in enumerate(names):
        feats, ans = items[n][kind], items[n]["ans"]
        for k in (0, 1):
            idx = np.flatnonzero((ans == k).ravel())
            if len(idx) > MAX_PER_CLASS:
                idx = np.sort(rng.choice(idx, MAX_PER_CLASS, replace=False))
            X.append(feats.reshape(-1, feats.shape[-1])[idx].astype(np.float32))
            y.append(np.full(len(idx), k)); g.append(np.full(len(idx), i))
    X, y, g = np.concatenate(X), np.concatenate(y), np.concatenate(g)
    if C is None:
        best = None
        for c in C_CHOICES:
            guess = np.empty_like(y)
            for i in range(len(names)):
                out = g == i
                guess[out] = classifier(c).fit(X[~out], y[~out]).predict(X[out])
            b = scores(y, guess)["balanced"]
            if best is None or b > best[0]:
                best = (b, c)
        C = best[1]
    return classifier(C).fit(X, y), C


def check(clf, item, kind):
    rows, cols = item["ans"].shape
    guess = clf.predict(item[kind].reshape(rows * cols, -1).astype(np.float32)).reshape(rows, cols)
    return guess, scores(item["ans"][item["ans"] >= 0], guess[item["ans"] >= 0])


ALONG = 7   # squares (about 0.5 mm) averaged along each finger before deciding finger / substrate


def along_fingers(p):
    """Average the 'finger' probability over ALONG squares left-right, i.e. along the fingers.
    Fingers are straight, so this removes the choppy edges without blurring across fingers
    (up-down), where finger and gap alternate every ~3 squares."""
    return cv2.blur(p.astype(np.float32), (ALONG, 1), borderType=cv2.BORDER_REFLECT)


def finger_probability(clf, item):
    """DINOv2 + classifier: chance that each square is finger, averaged along the fingers."""
    rows, cols = item["ans"].shape
    p = clf.predict_proba(item["dino"].reshape(rows * cols, -1).astype(np.float32))[:, list(clf.classes_).index(1)]
    return along_fingers(p.reshape(rows, cols))


def pixel_inputs(item, p_squares):
    """What the sharpening step looks at for every pixel: DINOv2's answer for the square around it
    (spread smoothly over the pixels) and the pixel's own colour (L, a, b)."""
    h, w = item["key"].shape
    p = np.clip(cv2.resize(p_squares.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR), 1e-4, 1 - 1e-4)
    return np.dstack([np.log(p / (1 - p)), lab(item["bgr"])]).astype(np.float32)


PIXELS_PER_TEMPLATE = 30000


def teach_sharpener(items, names, clf):
    """Sharpening step for one board type: a tiny classifier that combines DINOv2's answer for the
    square (where the fingers are) with each pixel's own colour (exactly where the edge is). Taught on
    the answer key's marked pixels of the listed templates; the 2 px edge band is never used."""
    rng = np.random.default_rng(SEED)
    X, y = [], []
    for n in names:
        inp = pixel_inputs(items[n], finger_probability(clf, items[n]))
        idx = np.flatnonzero((items[n]["key"] < 2).ravel())
        idx = rng.choice(idx, min(PIXELS_PER_TEMPLATE, len(idx)), replace=False)
        X.append(inp.reshape(-1, 4)[idx]); y.append(items[n]["key"].ravel()[idx])
    return classifier(1.0).fit(np.concatenate(X), np.concatenate(y))


def pixel_map(clf, item, sharpener=None):
    """DINOv2 + classifier -> finger / substrate per pixel on the rule grid (inside the comb).
    With a sharpener, the pixel's colour sets the exact edge; without, DINOv2's squares alone."""
    p = finger_probability(clf, item)
    h, w = item["key"].shape
    out = np.full((h, w), 2, np.uint8)
    t, b, l, r = item["box"]
    if sharpener is None:
        big = cv2.resize(p.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        out[t:b, l:r] = (big[t:b, l:r] > 0.5).astype(np.uint8)
    else:
        inp = pixel_inputs(item, p)[t:b, l:r]
        out[t:b, l:r] = sharpener.predict(inp.reshape(-1, 4)).reshape(b - t, r - l).astype(np.uint8)
    return out


def pixel_score(item, m):
    """Pixel agreement with the answer key on its marked pixels (finger and substrate weighted equally)."""
    k = item["key"]
    return scores(k[k < 2].astype(int), m[k < 2].astype(int))


def figures(items, maps, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    legend = [Patch(color=COLOURS[k] / 255, label=n) for k, n in enumerate(["substrate", "finger (electrode)", "not marked"])]

    def zoom(item):
        t, b, l, r = item["box"]
        y0, x0 = t + (b - t) // 3, l + (r - l) // 3
        return slice(y0, y0 + min(150, b - y0)), slice(x0, x0 + min(380, r - x0))

    fig, axes = plt.subplots(len(BOARD_TYPES), len(SENSORS) * 2, figsize=(18, 2.3 * len(BOARD_TYPES)))
    for i, bt in enumerate(BOARD_TYPES):
        for j, sensor in enumerate(SENSORS):
            it = items[f"type{bt:02d}_{sensor}"]
            sl = zoom(it)
            axes[i, 2 * j].imshow(cv2.cvtColor(it["bgr"][sl], cv2.COLOR_BGR2RGB))
            axes[i, 2 * j + 1].imshow(COLOURS[it["key"][sl]], interpolation="nearest")
            axes[i, 2 * j].set_title(f"type {bt} {sensor}", fontsize=8, loc="left")
            axes[i, 2 * j + 1].set_title("answer key", fontsize=8, loc="left")
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
    fig.legend(handles=legend, loc="lower center", ncol=3, fontsize=9)
    fig.suptitle("Answer key from the stripe-finder on the 16 pristine templates (close-ups)", fontsize=11)
    plt.tight_layout(rect=(0, 0.04, 1, 0.97)); plt.savefig(os.path.join(out, "answer_key.png"), dpi=95); plt.close(fig)

    names = [f"type{bt:02d}_{s}" for bt in BOARD_TYPES for s in CHECK]
    fig, axes = plt.subplots(len(names), 3, figsize=(12, 1.9 * len(names)))
    for i, n in enumerate(names):
        it = items[n]
        sl = zoom(it)
        sc = it["check_dino"]["balanced"]
        for ax, img, title in zip(axes[i], [cv2.cvtColor(it["bgr"][sl], cv2.COLOR_BGR2RGB), COLOURS[it["key"][sl]], COLOURS[maps[n][sl]]],
                                  [f"{n.replace('type', 'type ').replace('_', ' ')}: photo (never taught on)", "answer key (stripe-finder)",
                                   f"DINOv2 + pixel colour: {100 * it['pixel_dino']['balanced']:.1f}% of pixels agree"]):
            ax.imshow(img, interpolation="nearest")
            ax.set_title(title, fontsize=8, loc="left")
            ax.set_xticks([]); ax.set_yticks([])
    fig.legend(handles=legend, loc="lower center", ncol=3, fontsize=9)
    fig.suptitle("Check on templates DINOv2 was not taught on (taught on U1 + U2, checked on U3 + U4)", fontsize=11)
    plt.tight_layout(rect=(0, 0.03, 1, 0.98)); plt.savefig(os.path.join(out, "check_maps.png"), dpi=100); plt.close(fig)


def rotation_figure(items, maps, out):
    """All 16 templates, each mapped by a classifier that was not taught on that sensor."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(BOARD_TYPES), len(SENSORS) * 2, figsize=(18, 2.3 * len(BOARD_TYPES)))
    for i, bt in enumerate(BOARD_TYPES):
        for j, sensor in enumerate(SENSORS):
            n = f"type{bt:02d}_{sensor}"
            it = items[n]
            t, b, l, r = it["box"]
            y0, x0 = t + (b - t) // 3, l + (r - l) // 3
            sl = (slice(y0, y0 + min(150, b - y0)), slice(x0, x0 + min(380, r - x0)))
            axes[i, 2 * j].imshow(cv2.cvtColor(it["bgr"][sl], cv2.COLOR_BGR2RGB))
            axes[i, 2 * j + 1].imshow(COLOURS[maps[n][sl]], interpolation="nearest")
            axes[i, 2 * j].set_title(f"type {bt} {sensor}", fontsize=8, loc="left")
            axes[i, 2 * j + 1].set_title(f"DINOv2 + colour: {100 * it['rot_pixel']['balanced']:.1f}%", fontsize=8, loc="left")
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Every sensor checked: each one mapped by a classifier taught on the other three sensors (all board types)", fontsize=11)
    plt.tight_layout(rect=(0, 0, 1, 0.96)); plt.savefig(os.path.join(out, "check_maps_all.png"), dpi=95); plt.close(fig)


def run(model, repo_root=".", out=OUT):
    os.makedirs(out, exist_ok=True)
    items, start = {}, time.time()
    for bt in BOARD_TYPES:
        crops, _ = crop_sensors(os.path.join(repo_root, TEMPLATE.format(t=bt)), bt)
        for sensor in SENSORS:
            bgr = shrink(crops[sensor], rule_size(sensor))
            key, box = answer_key(bgr, sensor, bt)
            rgb = work_picture(crops[sensor], sensor)
            feats = describe(model, rgb)
            rows, cols = feats.shape[:2]
            patch = rgb.shape[0] // rows
            items[f"type{bt:02d}_{sensor}"] = dict(bgr=bgr, key=key, box=box, dino=feats.astype(np.float16),
                                                   colour=square_colours(rgb, rows, cols, patch),
                                                   ans=square_answers(key, rows, cols), board_type=bt, sensor=sensor)
            print(f"  type {bt:2d} {sensor} described ({time.time() - start:.0f} s)", flush=True)
    taught = [n for n in items if items[n]["sensor"] in TEACH]
    checked = [n for n in items if items[n]["sensor"] in CHECK]
    result = {"model": model.name, "teach_on": TEACH, "check_on": CHECK, "per_template": {}, "leave_one_type_out": {}}
    maps, sharpeners = {}, {}
    for kind in ("dino", "colour"):
        clf, C = teach(items, kind, taught)
        result[f"C_{kind}"] = C
        for n in checked:
            _, sc = check(clf, items[n], kind)
            items[n][f"check_{kind}"] = sc
            result["per_template"].setdefault(n, {})[kind] = sc
            if kind == "dino":
                bt = items[n]["board_type"]
                if bt not in sharpeners:
                    sharpeners[bt] = teach_sharpener(items, [m for m in taught if items[m]["board_type"] == bt], clf)
                maps[n] = pixel_map(clf, items[n], sharpeners[bt])
                result.setdefault("pixel_check", {})[n] = pixel_score(items[n], maps[n])
                items[n]["pixel_dino"] = result["pixel_check"][n]
        print(f"{'DINOv2' if kind == 'dino' else 'colour only'}: taught on {', '.join(TEACH)}, checked on {', '.join(CHECK)}: "
              + ", ".join(f"{n} {100 * items[n][f'check_{kind}']['balanced']:.0f}%" for n in checked), flush=True)
        for bt in BOARD_TYPES:
            left_out = [n for n in items if items[n]["board_type"] == bt]
            clf_t, _ = teach(items, kind, [n for n in items if items[n]["board_type"] != bt], C=C)
            vals = [check(clf_t, items[n], kind)[1]["balanced"] for n in left_out]
            result["leave_one_type_out"].setdefault(f"type{bt:02d}", {})[kind] = float(np.mean(vals))
    # Rotation: every sensor takes a turn at being the one left out (taught on the other three sensors
    # of all four board types), so all 16 templates get checked on something they were not taught on.
    rot_maps = {}
    for kind in ("dino", "colour"):
        for sensor in SENSORS:
            clf_s, _ = teach(items, kind, [n for n in items if items[n]["sensor"] != sensor], C=result[f"C_{kind}"])
            for n in [n for n in items if items[n]["sensor"] == sensor]:
                sc = check(clf_s, items[n], kind)[1]
                result.setdefault("rotation", {}).setdefault(n, {})[kind] = sc
                if kind == "dino":
                    items[n]["rot_dino"] = sc
                    same_type = [m for m in items if items[m]["sensor"] != sensor and items[m]["board_type"] == items[n]["board_type"]]
                    rot_maps[n] = pixel_map(clf_s, items[n], teach_sharpener(items, same_type, clf_s))
                    result.setdefault("rotation_pixel", {})[n] = pixel_score(items[n], rot_maps[n])
                    items[n]["rot_pixel"] = result["rotation_pixel"][n]
    print("sharpened maps, pixel agreement on U3 + U4: "
          + ", ".join(f"{n} {100 * v['balanced']:.1f}%" for n, v in result["pixel_check"].items()), flush=True)
    print("rotation (each sensor left out once, taught on the other three): "
          + ", ".join(f"{n} DINOv2 {100 * v['dino']['balanced']:.0f}% / colour {100 * v['colour']['balanced']:.0f}%"
                      for n, v in result["rotation"].items()), flush=True)
    print("left-out board type (taught on the other three types): "
          + "; ".join(f"type {k[4:]}: DINOv2 {100 * v['dino']:.0f}%, colour {100 * v['colour']:.0f}%"
                      for k, v in result["leave_one_type_out"].items()), flush=True)
    with open(os.path.join(out, "scores.json"), "w") as f:
        json.dump(result, f, indent=1)
    figures(items, maps, out)
    rotation_figure(items, rot_maps, out)
    return result


def main():
    print(f"loading {MODEL} (downloads once) ...", flush=True)
    run(DINOv2(MODEL))
    print(f"done: open {OUT}/answer_key.png, check_maps.png and scores.json")


if __name__ == "__main__":
    sys.exit(main())
