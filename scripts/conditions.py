"""Look up the test conditions (voltage, liquid, acid concentration) of each sample (figures and the conditions models).

What this does, in plain words
------------------------------
The figures colour the samples by how they were tested, and evaluate.py uses the same numbers as inputs
of the "conditions" models: the applied voltage (3 V or 5 V) and the liquid (DI water, adipic acid or
succinic acid, and its concentration).  Those come from results/idc_tests_summary.csv, which the
database step (build_db.py) rewrites on every build.

load_conditions() returns {(board_id, sensor, run_number): {"voltage_v", "electrolyte", "acid_mm"}}.
`electrolyte` is "DI water" when the masterlist names no acid; `acid_mm` is then 0.
"""
import csv

SUMMARY = "results/idc_tests_summary.csv"
ELECTROLYTES = ("DI water", "Adipic", "Succinic")      # fixed order = fixed colours in every figure


def number(text):
    return float(text) if text not in ("", None) else float("nan")


def load_conditions(path=SUMMARY):
    out = {}
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            board, sensor = r["board_sensor"].rsplit("_", 1)
            acid = r["acid"] or "DI water"
            out[board, sensor, int(r["run_number"])] = {
                "voltage_v": number(r["voltage_v"]),
                "electrolyte": acid,
                "acid_mm": number(r["concentration_mm"]) if r["acid"] else 0.0,
            }
    return out


def conditions_for(data, table):
    """Conditions in the same order as a load_split() result (missing -> NaN / 'unknown')."""
    blank = {"voltage_v": float("nan"), "electrolyte": "unknown", "acid_mm": float("nan")}
    rows = [table.get((b, ("U1", "U2", "U3", "U4")[s], int(r)), blank)
            for b, s, r in zip(data["board"], data["sensor"], data["run"])]
    return {k: [row[k] for row in rows] for k in blank}
