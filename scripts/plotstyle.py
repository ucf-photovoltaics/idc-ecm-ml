"""One look for every figure in the report (colours, fonts, sizes).  Imported by the figure scripts.

What this does, in plain words
------------------------------
Every figure uses the same colour for the same thing, so a reader learns it once:
  model = blue, dummy (negative control) = orange, positive control = aqua;
  liquids: DI water = blue, adipic acid = orange, succinic acid = aqua;  voltage: 3 V = blue, 5 V = orange.
These three colours were checked with a colour-blind checker (they stay apart for the common
kinds of colour blindness).  Orange and aqua are pale on white, so they always come with a
legend or a label, and the dummy is also drawn dashed.

Numbers that run from small to large (time to failure, counts) use ONE colour from light to
dark.  The attribution maps, where the sign matters, use red (shortens the predicted life),
grey (no effect) and blue (lengthens it).

Sizes are in inches: the report's text is 6.5 in wide, so a full-width figure is 6.5 in.
"""
import matplotlib

matplotlib.use("Agg")                      # draw to files, no window
import matplotlib.pyplot as plt            # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e4e3de", "#a8a7a1"

MODEL_LOOK = {   # name -> (legend text, colour, line style, marker)
    "model": ("model", BLUE, "-", "o"),
    "dummy": ("dummy (negative control)", ORANGE, "--", "s"),
    "positive_control": ("positive control (leaks the answer)", AQUA, "-", "^"),
}
ELECTROLYTE_COLORS = {"DI water": BLUE, "Adipic": ORANGE, "Succinic": AQUA, "unknown": AXIS}
VOLTAGE_COLORS = {3.0: BLUE, 5.0: ORANGE}

SEQUENTIAL = LinearSegmentedColormap.from_list(
    "blue_ramp", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
DIVERGING = LinearSegmentedColormap.from_list(
    "red_grey_blue", ["#a8292a", "#ec4647", "#efefef", "#257de0", "#0e3d7e"])

FULL_WIDTH = 6.5

plt.rcParams.update({
    "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 2.0, "lines.markersize": 5, "legend.frameon": False,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
    "image.interpolation": "nearest",
})


def save(fig, path):
    """Write a figure as PDF (for the report) and close it."""
    fig.savefig(path, metadata={"CreationDate": None})     # no time stamp: same data -> same file
    plt.close(fig)
    print(f"wrote {path}")
