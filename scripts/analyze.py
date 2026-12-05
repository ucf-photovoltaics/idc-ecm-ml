"""What has the trained model learned?  Run with:  uv run python scripts/analyze.py   Writes results/analysis.json.

What this does, in plain words
------------------------------
Runs after training, next to scoring, and asks two questions.  Nothing here changes the model.

1. UMAP map ("what does the model think is similar?").
   Every sample (training and held-out) goes through the model, and we keep what the model
   computes just before its final answer (`embed`; for the baseline, its HIDDEN numbers).  UMAP
   squeezes those many numbers into 2 per sample, keeping samples that the model treats alike
   close together.  The figure colours the dots by time to failure and by test voltage: if dots
   group by VOLTAGE more than by time to failure, the model has mostly learned how a sensor was
   tested, not how it degraded.  UMAP never sees the time to failure.

2. Attribution maps ("which part of the picture moved the guess?").
   For one held-out sample per sensor (U1: its shortest-lived, U2 and U3: one-third and two-thirds
   of the way up the list, U4: its longest-lived, so the four span the range), we cover one small square of the
   EXPOSED picture with the same square of the PRISTINE picture ("undo the damage here") and ask
   the model again.  Repeating this over the whole picture gives a map:
       map value = guess with the real exposed square - guess with the square cleaned up
   in log10 ms.  Negative (red) = this region's appearance SHORTENED the predicted life;
   positive (blue) = lengthened it; grey = the model ignores it.  This "occlusion" test is a
   cheap, model-agnostic cousin of SHAP values: it only needs model.predict.

Also stored: the pictures shown in the figure (shrunk), and the settings.
"""
import json
import os

import cv2
import numpy as np

from conditions import conditions_for, load_conditions
from data_io import load_split, read_pictures
from evaluate import dump
from model import PIXELS, SEED, Baseline

TRAIN, EVAL, OUT = "data/inputs/train.safetensors", "data/inputs/eval.safetensors", "results/analysis.json"
UMAP_NEIGHBOURS = 15     # how many neighbours UMAP keeps together (bigger = more global picture)
UMAP_MIN_DIST = 0.3      # how tightly UMAP may pack dots (bigger = more evenly spread)
PATCH = max(2, PIXELS // 8)        # side of the covered square, in model pixels
STEP = max(1, PATCH // 2)          # how far the square moves each time
SHOW = 240                         # longest side, in pixels, of the pictures stored for the figure


def features(model, data):
    """What the model computes before its answer; the flattened pictures if it offers nothing."""
    if hasattr(model, "embed"):
        return np.asarray(model.embed(data["x"], data["sensor"]), np.float64)
    return data["x"].reshape(len(data["x"]), -1).astype(np.float64)


def umap_coordinates(z_train, z_test):
    """2-D UMAP of all samples.  Columns are rescaled with the TRAINING samples' mean and spread."""
    import umap
    mean, std = z_train.mean(axis=0), z_train.std(axis=0)
    keep = std > 1e-9                                  # drop numbers that never change (e.g. unused hidden units)
    z = (np.vstack([z_train, z_test])[:, keep] - mean[keep]) / std[keep]
    reducer = umap.UMAP(n_neighbors=UMAP_NEIGHBOURS, min_dist=UMAP_MIN_DIST, random_state=SEED)
    return reducer.fit_transform(z), int(keep.sum())


def occlusion_map(model, x, sensor):
    """Map [P, P] of (guess as is) - (guess with each square of the exposed layer replaced by pristine)."""
    p = x.shape[-1]
    starts = list(range(0, p - PATCH + 1, STEP))
    variants, boxes = [], []
    for r in starts:
        for c in starts:
            v = x.copy()
            v[1, r:r + PATCH, c:c + PATCH] = x[0, r:r + PATCH, c:c + PATCH]
            variants.append(v)
            boxes.append((r, c))
    base = float(model.predict(x[None], np.array([sensor]))[0])
    cleaned = model.predict(np.stack(variants), np.full(len(variants), sensor))
    total, count = np.zeros((p, p)), np.zeros((p, p))
    for (r, c), g in zip(boxes, cleaned):
        total[r:r + PATCH, c:c + PATCH] += base - g
        count[r:r + PATCH, c:c + PATCH] += 1
    return total / np.maximum(count, 1), base


def shrink_for_figure(picture):
    h, w = picture.shape
    f = SHOW / max(h, w)
    return cv2.resize(picture, (max(1, round(w * f)), max(1, round(h * f))), interpolation=cv2.INTER_AREA)


def main():
    model = Baseline.load("build/model/model.npz")
    train, test = load_split(TRAIN, pixels=PIXELS), load_split(EVAL, pixels=PIXELS)
    table = load_conditions()
    z_train, z_test = features(model, train), features(model, test)
    coords, n_features = umap_coordinates(z_train, z_test)

    points = {"split": ["training"] * len(z_train) + ["held-out"] * len(z_test), "x": coords[:, 0], "y": coords[:, 1],
              "log_ttf": np.r_[np.log10(train["y_ms"]), np.log10(test["y_ms"])],
              "sensor": [("U1", "U2", "U3", "U4")[k] for k in np.r_[train["sensor"], test["sensor"]]]}
    for key, values in conditions_for(train, table).items():
        points[key] = values + conditions_for(test, table)[key]

    examples, rows = [], []
    for k in range(4):                     # U1 = its shortest-lived, U2 / U3 = in between, U4 = its longest-lived
        members = np.nonzero(test["sensor"] == k)[0]
        if len(members):
            ordered = members[np.argsort(test["y_ms"][members], kind="stable")]
            rows.append(int(ordered[round(k / 3 * (len(ordered) - 1))]))
    for i, picture in zip(rows, read_pictures(EVAL, test, rows)):
        effect, guess = occlusion_map(model, test["x"][i], int(test["sensor"][i]))
        examples.append({"board": test["board"][i], "sensor": ("U1", "U2", "U3", "U4")[test["sensor"][i]],
                         "y_true": float(np.log10(test["y_ms"][i])), "y_pred": guess, "map": effect,
                         "pristine": shrink_for_figure(picture[0]), "exposed": shrink_for_figure(picture[1])})
        print(f"attribution map: held-out {examples[-1]['board']} {examples[-1]['sensor']}, true {examples[-1]['y_true']:.2f}, "
              f"guess {guess:.2f}, strongest square {np.abs(effect).max():.3f} log10 ms", flush=True)

    dump({"umap": {"n_neighbours": UMAP_NEIGHBOURS, "min_dist": UMAP_MIN_DIST, "seed": SEED,
                   "features": "output of model.embed()" if hasattr(model, "embed") else "the flattened pictures",
                   "n_features": n_features, "points": points},
          "attribution": {"method": "occlusion: exposed square replaced by the pristine square",
                          "patch": PATCH, "step": STEP, "pixels": PIXELS, "examples": examples}}, OUT)
    print(f"UMAP of {len(coords)} samples from {n_features} model features; wrote {OUT}")


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    main()
