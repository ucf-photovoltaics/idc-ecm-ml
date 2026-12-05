"""Look at the TRAINING data before (and next to) the model.  Run with:  uv run python scripts/explore.py

What this does, in plain words
------------------------------
Uses ONLY the training file (the held-out boards stay unseen here too), plus the test
conditions from conditions.py.  Writes:

  results/figures/pairplot.pdf   every pair of a few numbers plotted against each other, one dot per
                                 sensor, coloured by the liquid.  The numbers:
                                   log10 time to failure (ms)      what the model must guess
                                   voltage (V), acid (mM)          how the sensor was tested (NOT model inputs)
                                   changed pixels (%)              share of pixels where the exposed picture
                                                                   differs clearly from the pristine template
                                   darkening                       how much darker the exposed picture is
                                 The last two are simple, rule-based "how much changed" numbers from the
                                 same pictures the model sees (no training).
  results/figures/crops.pdf      what one sample looks like: pristine template, and the exposed picture of
                                 the shortest- and longest-lived training sensor, for U1 to U4.
  results/explore.json           the numbers the report quotes (rank correlations, medians, counts).

Spearman's rho (rank correlation) is used: +1 = the two always rise together, -1 = one falls as
the other rises, 0 = no relation.  It only looks at order, so a few extreme times cannot dominate.
"""
import json
import os

import cv2
import numpy as np
import pandas as pd

from conditions import ELECTROLYTES, conditions_for, load_conditions
from data_io import load_split, read_pictures
from metrics import spearman
from plotstyle import AXIS, ELECTROLYTE_COLORS, FULL_WIDTH, INK2, plt, save

TRAIN, OUT_JSON, FIG_DIR = "data/inputs/train.safetensors", "results/explore.json", "results/figures"
PIXELS = 64            # pictures are shrunk to this size for the two rule-based numbers
CHANGE_LEVEL = 0.15    # a pixel "changed" if pristine and exposed differ by more than this (0-1 grey scale)
SHOW = 360             # longest side, in pixels, of each picture in crops.pdf

COLUMNS = {   # table column -> axis label
    "log_ttf": "log10 time to failure (ms)",
    "voltage_v": "voltage (V)",
    "acid_mm": "acid (mM)",
    "changed_pct": "changed pixels (%)",
    "darkening": "darkening",
}


def image_numbers(x):
    """Two rule-based numbers per sample from pictures [N, 2, P, P] (0-1): changed share (%) and darkening."""
    diff = x[:, 1] - x[:, 0]                                    # exposed minus pristine
    changed = (np.abs(diff) > CHANGE_LEVEL).mean(axis=(1, 2)) * 100
    darkening = -diff.mean(axis=(1, 2))                         # positive = exposed is darker
    return changed, darkening


def pairplot(table, path):
    import seaborn as sns
    shown = table.rename(columns=COLUMNS)
    order = [e for e in ELECTROLYTES if e in set(table["electrolyte"])]
    grid = sns.pairplot(shown, vars=list(COLUMNS.values()), hue="electrolyte", hue_order=order,
                        palette=ELECTROLYTE_COLORS, diag_kind="hist", corner=True, height=1.25,
                        plot_kws={"s": 12, "alpha": 0.75, "edgecolor": "white", "linewidth": 0.4},
                        diag_kws={"element": "step", "fill": False, "linewidth": 1.2})
    grid.figure.set_size_inches(FULL_WIDTH, FULL_WIDTH * 0.92)
    if grid.legend is not None:
        grid.legend.set_title("liquid")
        sns.move_legend(grid, "upper right", bbox_to_anchor=(0.92, 0.92), frameon=False)
    grid.figure.suptitle("Training sensors: time to failure, test conditions and simple picture numbers",
                         x=0.02, ha="left", y=1.0, fontsize=9)
    save(grid.figure, path)


def fit_long_side(picture, longest):
    h, w = picture.shape
    f = longest / max(h, w)
    return cv2.resize(picture, (max(1, round(w * f)), max(1, round(h * f))), interpolation=cv2.INTER_AREA)


def crops_figure(data, path):
    """Columns U1-U4 (each as wide as its shape needs); rows: pristine template, exposed of the
    shortest-lived training sensor, exposed of the longest-lived one."""
    picks = []
    for k in range(4):
        rows = np.nonzero(data["sensor"] == k)[0]
        picks += [rows[np.argmin(data["y_ms"][rows])], rows[np.argmax(data["y_ms"][rows])]]
    pictures = read_pictures(TRAIN, data, picks)
    aspect = [pictures[2 * k][0].shape[1] / pictures[2 * k][0].shape[0] for k in range(4)]   # width / height
    fig, axes = plt.subplots(3, 4, figsize=(FULL_WIDTH, FULL_WIDTH * 3 / sum(aspect) + 0.9),
                             gridspec_kw={"width_ratios": aspect, "hspace": 0.28, "wspace": 0.06})
    row_names = ("pristine template", "shortest-lived", "longest-lived")
    for k in range(4):
        short, long_ = picks[2 * k], picks[2 * k + 1]
        cells = [(pictures[2 * k][0], ""), (pictures[2 * k][1], f"{data['y_ms'][short] / 1000:.0f} s"),
                 (pictures[2 * k + 1][1], f"{data['y_ms'][long_] / 1000:.0f} s")]
        for r, (picture, label) in enumerate(cells):
            ax = axes[r, k]
            ax.imshow(fit_long_side(picture, SHOW), cmap="gray", vmin=0, vmax=255, aspect="auto",
                      interpolation="antialiased")
            ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
            for side in ax.spines.values():
                side.set_visible(True), side.set_color(AXIS), side.set_linewidth(0.5)
            if r == 0:
                ax.set_title(f"U{k + 1}", fontsize=8.5)
            if label:
                ax.set_xlabel(f"failed after {label}" if k == 0 else label, fontsize=7, color=INK2, labelpad=2)
            if k == 0:
                ax.set_ylabel(row_names[r], fontsize=7.5)
    fig.suptitle("What the model gets: pristine template and exposed picture of one sensor\n"
                 "(training boards; for each sensor, the shortest- and the longest-lived)",
                 x=0.02, ha="left", fontsize=9, y=1.01)
    save(fig, path)


def main():
    data = load_split(TRAIN, pixels=PIXELS)
    cond = conditions_for(data, load_conditions())
    changed, darkening = image_numbers(data["x"])
    table = pd.DataFrame({"log_ttf": np.log10(data["y_ms"]), "voltage_v": cond["voltage_v"],
                          "acid_mm": cond["acid_mm"], "changed_pct": changed, "darkening": darkening,
                          "electrolyte": cond["electrolyte"], "sensor": data["sensor"]})
    os.makedirs(FIG_DIR, exist_ok=True)
    pairplot(table, f"{FIG_DIR}/pairplot.pdf")
    crops_figure(data, f"{FIG_DIR}/crops.pdf")

    rho = {}
    for col in ("voltage_v", "acid_mm", "changed_pct", "darkening"):
        ok = np.isfinite(table[col].to_numpy(float))
        rho[col] = spearman(table["log_ttf"].to_numpy()[ok], table[col].to_numpy(float)[ok])
    median_s = lambda rows: float(np.median(data["y_ms"][rows]) / 1000) if rows.any() else None
    summary = {
        "n_samples": int(len(table)), "n_boards": int(len(set(data["board"]))),
        "n_missing_conditions": int(sum(e == "unknown" for e in cond["electrolyte"])),
        "pixels": PIXELS, "change_level": CHANGE_LEVEL,
        "spearman_with_log_ttf": rho,
        "median_ttf_s": {
            "3V": median_s(table["voltage_v"].to_numpy() == 3.0), "5V": median_s(table["voltage_v"].to_numpy() == 5.0),
            **{e: median_s(table["electrolyte"].to_numpy() == e) for e in ELECTROLYTES},
        },
        "count": {e: int((table["electrolyte"] == e).sum()) for e in ELECTROLYTES},
    }
    with open(OUT_JSON + ".tmp", "w") as fh:
        json.dump(summary, fh, indent=2)
    os.replace(OUT_JSON + ".tmp", OUT_JSON)
    print(f"{len(table)} training sensors; rank correlation with log10 time to failure: "
          + ", ".join(f"{COLUMNS[k]} {v:+.2f}" for k, v in rho.items() if v is not None))
    print(f"wrote {OUT_JSON}")


if __name__ == "__main__":
    main()
