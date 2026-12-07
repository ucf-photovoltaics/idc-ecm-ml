"""Draw the report's model figures.  Run with:  uv run python scripts/make_figures.py

What this does, in plain words
------------------------------
Reads ONLY results/results.json and results/analysis.json (nothing is recomputed here) and writes
PDF pictures into results/figures/.  (The two data-exploration figures, pairplot.pdf and crops.pdf,
are drawn by explore.py.)

  training_curve.pdf  loss after every epoch on the training samples and on the check set, against
                      the guess-the-average level.  Shows whether training works and where it starts to memorise.
  roc.pdf             how well each model separates short-lived from long-lived held-out sensors at every
                      possible cut-off.  Diagonal = coin flip; top-left corner = perfect.  AUC in the legend.
  confusion.pdf       the same question at ONE cut-off (the training median): how many held-out sensors
                      each model put in the right box.
  parity.pdf          guessed vs. true log10 time to failure, one panel per model.  Diagonal = perfect.
  umap.pdf            the UMAP map from analyze.py, coloured by time to failure and by test voltage.
  attribution.pdf     the attribution (occlusion) maps from analyze.py, one held-out sensor per row.
  damage_vs_ttf.pdf   measured damage (colour rule, DINOv2) against time to failure for every sensor,
                      coloured by board type (from results/dino/all_sensors.json).

Colours are the same everywhere (see plotstyle.py).
"""
import json
import os

import cv2
import numpy as np
import pandas as pd

from plotstyle import (AXIS, DIVERGING, FULL_WIDTH, INK, INK2, MODEL_LOOK, SEQUENTIAL, SHORT, TYPE_COLORS,
                       VOLTAGE_COLORS, plt, save)

RESULTS, ANALYSIS, OUT_DIR = "results/results.json", "results/analysis.json", "results/figures"
DAMAGE = "results/dino/all_sensors.json"
ORDER = ("damage", "conditions", "model", "positive_control")  # the four panels of the confusion and parity figures


def f2(v):
    return "n/a" if v is None else f"{v:.2f}"


def training_curve(r, path):
    h = r["training"]
    fig, ax = plt.subplots(figsize=(FULL_WIDTH * 0.62, 2.5))
    ax.axhline(h["dummy_val_loss"], color=MODEL_LOOK["dummy"][1], ls="--", lw=1.5,
               label="dummy on the check set (guess the average)")
    ax.plot(h["epoch"], h["train_loss"], color=MODEL_LOOK["model"][1], ls=":", lw=1.8, label="picture baseline, training samples")
    ax.plot(h["epoch"], h["val_loss"], color=MODEL_LOOK["model"][1], lw=2, label="picture baseline, check set (20% of training)")
    ax.axvline(h["best_epoch"], color=AXIS, lw=1)
    ax.annotate(f"kept: epoch {h['best_epoch']}", (h["best_epoch"], 0.03), xytext=(4, 0), textcoords="offset points",
                fontsize=7, color=INK2, va="bottom")
    ax.set(xlabel="epoch (passes over the training samples)", ylabel="error (1.0 = guess the average)",
           xlim=(0, h["epochs"]), ylim=(0, 1.7 * max([h["dummy_val_loss"]] + h["train_loss"] + h["val_loss"])))
    ax.set_title("Training curve", loc="left")
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="none", framealpha=1)
    save(fig, path)


def roc(r, path):
    t = r["test"]
    fig, ax = plt.subplots(figsize=(FULL_WIDTH * 0.48, FULL_WIDTH * 0.46))
    ax.plot([0, 1], [0, 1], color=AXIS, lw=0.8)
    for name in ("dummy", "positive_control", "model", "type_sensor", "colour", "dino", "damage_type", "conditions",
                 "damage"):                                                         # main model last = on top
        if name not in t["models"]:
            continue
        m = t["models"][name]
        label, color, ls, _ = MODEL_LOOK[name]
        ax.plot(m["roc"]["fpr"], m["roc"]["tpr"], color=color, ls=ls, lw=2,
                label=f"{label}: AUC {f2(m['metrics']['auc'])}")
    ax.set(xlabel="false-positive rate (long-lived called short)", ylabel="true-positive rate (short-lived caught)",
           xlim=(0, 1), ylim=(0, 1.01), aspect="equal")
    ax.set_title("ROC, held-out sensors", loc="left")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], loc="upper left", bbox_to_anchor=(0, -0.2), fontsize=7)
    save(fig, path)


def confusion(r, path):
    t = r["test"]
    order = [k for k in ORDER if k in t["models"]]
    fig, axes = plt.subplots(1, len(order), figsize=(FULL_WIDTH, 2.5), gridspec_kw={"wspace": 0.25})
    names = ("short", "long")
    top = max(max(max(row) for row in t["models"][k]["metrics"]["confusion"]) for k in order)
    for ax, name in zip(axes, order):
        m = t["models"][name]["metrics"]
        table = np.array(m["confusion"])
        ax.imshow(table, cmap=SEQUENTIAL, vmin=0, vmax=top)
        for i in range(2):
            for j in range(2):
                dark = table[i, j] > 0.55 * top
                ax.text(j, i, str(table[i, j]), ha="center", va="center", fontsize=10,
                        color="white" if dark else INK)
        ax.set_xticks([0, 1], [f"guessed\n{n}" for n in names])
        ax.set_yticks([0, 1], [f"truly\n{n}" for n in names] if name == order[0] else ["", ""])
        ax.tick_params(length=0)
        ax.grid(False)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_title(f"{SHORT[name]}\nbal. acc. {f2(m['balanced_accuracy'])}", fontsize=7.5, loc="left")
    fig.suptitle(f"Held-out sensors sorted at the training median ({10 ** t['threshold_log10_ms'] / 1000:.0f} s)",
                 x=0.02, ha="left", y=1.08, fontsize=9)
    save(fig, path)


def parity(r, path):
    t = r["test"]
    order = [k for k in ORDER if k in t["models"]]
    values = t["y_true"] + [v for k in order for v in t["models"][k]["y_pred"]]
    lo, hi = np.floor(min(values) * 2) / 2, np.ceil(max(values) * 2) / 2
    fig, axes = plt.subplots(1, len(order), figsize=(FULL_WIDTH, 2.4), sharey=True, gridspec_kw={"wspace": 0.12})
    for ax, name in zip(axes, order):
        m = t["models"][name]
        label, color, _, marker = MODEL_LOOK[name]
        ax.plot([lo, hi], [lo, hi], color=AXIS, lw=0.8)
        ax.scatter(t["y_true"], m["y_pred"], s=20, color=color, marker=marker, edgecolor="white", linewidth=0.5)
        ax.set(xlim=(lo, hi), ylim=(lo, hi), aspect="equal", xlabel="true log10(ms)")
        ax.set_title(f"{SHORT[name]}\n$R^2$ {f2(m['metrics']['r2'])}", loc="left", fontsize=7.5)
    axes[0].set_ylabel("guessed log10(ms)")
    save(fig, path)


def damage_vs_ttf(path):
    """Every sensor: measured damage (mean of gap and finger share) against time to failure, by board type."""
    df = pd.json_normalize(json.load(open(DAMAGE))["sensors"], sep="_")
    fig, axes = plt.subplots(1, 2, figsize=(FULL_WIDTH * 0.85, 2.6), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, (m, name) in zip(axes, (("rule", "colour rule"), ("dino", "DINOv2"))):
        damage = 50 * (df[f"{m}_shares_deposit"] + df[f"{m}_shares_corroded"]) + 0.1
        for t, color in TYPE_COLORS.items():
            pick = df["board_type"] == t
            ax.scatter(damage[pick], df["ttf_s"][pick], s=9, color=color, alpha=0.75, linewidth=0,
                       label=f"{t} ({'copper' if t < 7 else 'ENEPIG'})")
        ax.set(xscale="log", yscale="log", xlabel=f"damage, {name} (% of comb)")
        ax.set_title(name, loc="left", fontsize=8)
    axes[0].set_ylabel("time to failure (s)")
    axes[1].legend(fontsize=7, loc="center left", bbox_to_anchor=(1.02, 0.5), markerscale=1.5, title="board type",
                   title_fontsize=7)                            # outside the plot, so it never covers dots
    fig.suptitle("Measured damage vs time to failure, all sensors (the photo is taken after the test)",
                 x=0.02, ha="left", y=1.03, fontsize=9)
    save(fig, path)


def umap_figure(a, path):
    pts = a["umap"]["points"]
    x, y, log_ttf = np.array(pts["x"]), np.array(pts["y"]), np.array(pts["log_ttf"])
    held = np.array(pts["split"]) == "held-out"
    volts = np.array([np.nan if v is None else v for v in pts["voltage_v"]], float)
    fig, axes = plt.subplots(1, 2, figsize=(FULL_WIDTH, 3.0), gridspec_kw={"wspace": 0.42})
    # Left: time to failure (one colour, light = short, dark = long); held-out drawn larger with a dark ring.
    ax = axes[0]
    ax.scatter(x[~held], y[~held], c=log_ttf[~held], cmap=SEQUENTIAL, s=14, edgecolor="white", linewidth=0.4,
               vmin=log_ttf.min(), vmax=log_ttf.max(), label="training")
    sc = ax.scatter(x[held], y[held], c=log_ttf[held], cmap=SEQUENTIAL, s=30, marker="D", edgecolor=INK, linewidth=0.7,
                    vmin=log_ttf.min(), vmax=log_ttf.max(), label="held-out")
    bar = fig.colorbar(sc, ax=ax, fraction=0.05, pad=0.02)
    bar.set_label("log10 time to failure (ms)", fontsize=7.5)
    bar.outline.set_visible(False)
    ax.set_title("coloured by time to failure", loc="left", fontsize=8)
    leg = ax.legend(loc="best", fontsize=7, markerscale=0.9)
    for handle in leg.legend_handles:
        handle.set_facecolor(AXIS)
    # Right: test voltage (not a model input).
    ax = axes[1]
    for v, color in VOLTAGE_COLORS.items():
        for mask, size, marker, edge in ((~held, 14, "o", "white"), (held, 30, "D", INK)):
            pick = mask & (volts == v)
            ax.scatter(x[pick], y[pick], s=size, marker=marker, color=color, edgecolor=edge, linewidth=0.5,
                       label=f"{v:.0f} V" if marker == "o" else None)
    ax.set_title("coloured by test voltage (not a model input)", loc="left", fontsize=8)
    ax.legend(loc="best", fontsize=7)
    for ax in axes:
        ax.set_xticks([]), ax.set_yticks([])
        ax.set(xlabel="UMAP 1", ylabel="UMAP 2" if ax is axes[0] else "")
    fig.suptitle(f"UMAP of the model's internal values ({a['umap']['n_features']} per sensor); "
                 "dots = training, diamonds = held-out sensors", x=0.02, ha="left", y=1.02, fontsize=9)
    save(fig, path)


def attribution_figure(a, path):
    """Columns = the held-out examples (each as wide as its shape needs); rows = pristine, exposed, effect."""
    ex = a["attribution"]["examples"]
    limit = max(1e-6, max(float(np.abs(np.array(e["map"])).max()) for e in ex))
    # Column widths follow each picture's shape, with a floor so the labels of thin sensors (U3, U4) fit.
    aspect = [max(0.62, np.array(e["exposed"]).shape[1] / np.array(e["exposed"]).shape[0]) for e in ex]
    fig, axes = plt.subplots(3, len(ex), figsize=(FULL_WIDTH, FULL_WIDTH * 3 / sum(aspect) * 0.86 + 1.0),
                             gridspec_kw={"width_ratios": aspect, "hspace": 0.12, "wspace": 0.06})
    axes = axes.reshape(3, len(ex))
    for col, e in zip(axes.T, ex):
        pristine, exposed = np.array(e["pristine"], np.uint8), np.array(e["exposed"], np.uint8)
        # The map lives on the square model input; stretching it back to the picture's shape undoes the squeeze.
        effect = cv2.resize(np.array(e["map"], np.float32), exposed.shape[::-1], interpolation=cv2.INTER_LINEAR)
        col[0].imshow(pristine, cmap="gray", vmin=0, vmax=255, aspect="equal", interpolation="antialiased")
        col[1].imshow(exposed, cmap="gray", vmin=0, vmax=255, aspect="equal", interpolation="antialiased")
        col[2].imshow(exposed, cmap="gray", vmin=0, vmax=255, aspect="equal", interpolation="antialiased")
        im = col[2].imshow(effect, cmap=DIVERGING, vmin=-limit, vmax=limit, alpha=0.7, aspect="equal")
        col[0].set_title(f"{e['sensor']}\n{e['board']}", fontsize=7)
        col[2].set_xlabel(f"true {10 ** e['y_true'] / 1000:.0f} s\nguess {10 ** e['y_pred'] / 1000:.0f} s",
                          fontsize=7, color=INK2, labelpad=2)
        for ax in col:
            ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
            for side in ax.spines.values():
                side.set_visible(True), side.set_color(AXIS), side.set_linewidth(0.5)
    for ax, name in zip(axes[:, 0], ("pristine template", "exposed", "effect on\nthe guess")):
        ax.set_ylabel(name, fontsize=7.5)
    bar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.035, pad=0.09, orientation="horizontal", aspect=45)
    bar.set_label("change in guessed log10(ms) caused by this region:  red = shortens the predicted life, "
                  "blue = lengthens it, grey = ignored", fontsize=7)
    bar.outline.set_visible(False)
    fig.suptitle(f"Attribution (occlusion) on held-out sensors: each {a['attribution']['patch']}x{a['attribution']['patch']}"
                 f" square of the {a['attribution']['pixels']}x{a['attribution']['pixels']} model input is swapped for the"
                 " pristine square", x=0.02, ha="left", y=1.0, fontsize=9)
    save(fig, path)


def main():
    with open(RESULTS) as fh:
        results = json.load(fh)
    with open(ANALYSIS) as fh:
        analysis = json.load(fh)
    os.makedirs(OUT_DIR, exist_ok=True)
    for name, draw in (("training_curve", training_curve), ("roc", roc), ("confusion", confusion),
                       ("parity", parity)):
        draw(results, f"{OUT_DIR}/{name}.pdf")
    umap_figure(analysis, f"{OUT_DIR}/umap.pdf")
    damage_vs_ttf(f"{OUT_DIR}/damage_vs_ttf.pdf")
    attribution_figure(analysis, f"{OUT_DIR}/attribution.pdf")


if __name__ == "__main__":
    main()
