"""Score the trained model on the HELD-OUT file, next to a negative and a positive control.
Run with:  uv run python scripts/evaluate.py      Writes results/results.json.

What this does, in plain words
------------------------------
The held-out file (data/inputs/eval.safetensors) holds boards the model never saw while
training.  Here every "model" guesses log10(time to failure) for those sensors:

  model              the picture baseline trained by train.py (32 x 32 pictures -> MLP).
  type_sensor        no pictures at all: board type (finish) and sensor (U1-U4) only.
  colour, dino       one measured number pair each: the share of gaps covered with deposit and of
                     fingers corroded, from the colour rule (seg_rule.py) or from DINOv2
                     (dino_exposed.py), on the full-resolution scans.  A straight line (Ridge).
  damage_type        colour + DINOv2 damage + board type + sensor -> the same small MLP as the
                     baseline (model.make_mlp).
  conditions         FORECAST: only what is known before the test (voltage, liquid, acid
                     concentration, board type, sensor) -> the same MLP.
  damage             THE MAIN MODEL: damage + test conditions + board type + sensor -> MLP.
  Damage was MEASURED by dino_exposed.py --all (results/dino/all_sensors.json); only the small
  regressions are fitted, on the training boards only, and each is also scored by 5-fold
  cross-validation on the training boards (results.json "damage" -> "cv").
  dummy              NEGATIVE control: ignores the pictures and always guesses the training
                     average.  Any real model must beat this.  It scores R2 <= 0 and AUC 0.5
                     by construction; if it ever does not, the scoring code is broken.
  positive_control   POSITIVE control: cheats on purpose.  It reads the last time stamp of the
                     sensor's current-vs-time curve, which IS the time to failure (a label
                     leak, see curve_arrays.py), and fits a straight line to it using the
                     TRAINING samples.  It must score very well; if it does not, the
                     pipeline (loading, ordering, scoring) is broken.  Sensors with no current
                     file get the training average, so it is not perfect.

Numbers reported for each (all on the held-out file):
  R2, MAE, RMSE, Spearman   how close the guesses are (log10 ms; see metrics.py)
  AUC                       can the guess tell short-lived sensors (below the training MEDIAN
                            time to failure) from long-lived ones?  0.5 = coin flip.
  confusion, accuracy       the same question with one cut-off: a guess below the training median
                            means "predicted short-lived".  Balanced accuracy averages the share of
                            short-lived and of long-lived sensors called correctly (0.5 = coin flip).
  95% intervals             re-drawing whole boards 1000 times (board_bootstrap_ci).

Everything the report needs goes into results/results.json; figures and the report are made
from that file alone.
"""
import json
import os
import re
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import confusion_matrix, r2_score, roc_curve
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import metrics as K
from conditions import conditions_for, load_conditions
from data_io import load_split
from make_tensors import SENSORS
from model import PIXELS, SEED, inputs, make_mlp

TRAIN, EVAL = "data/inputs/train.safetensors", "data/inputs/eval.safetensors"
OUT = "results/results.json"
DAMAGE = "results/dino/all_sensors.json"
N_BOOT = 1000
LABELS = {
    "model": "Picture baseline (32x32 pictures, MLP)",
    "type_sensor": "Board type + sensor only (no pictures)",
    "colour": "Damage: colour rule (Ridge)",
    "dino": "Damage: DINOv2 (Ridge)",
    "damage_type": "Damage + board type + sensor (MLP)",
    "conditions": "Test conditions + board type + sensor, no pictures (forecast, MLP)",
    "damage": "Damage + test conditions + board type + sensor (MLP)",
    "dummy": "Dummy: always the training average (negative control)",
    "positive_control": "Last current time stamp (positive control; leaks the answer on purpose)",
}


def features(data, table):
    """One row per sample: measured damage (log10 of share + 1%), test conditions, and 0/1 columns."""
    df = pd.json_normalize(json.load(open(DAMAGE))["sensors"], sep="_").set_index(["board_id", "sensor"])
    rows = df.reindex(list(zip(data["board"], [SENSORS[k] for k in data["sensor"]])))
    out = pd.DataFrame({f"{m}_{part}": np.log10(rows[f"{m}_shares_{part}"].to_numpy() + 0.01)
                        for m in ("rule", "dino") for part in ("deposit", "corroded")})
    cond = conditions_for(data, table)
    out["voltage"], out["acid_mm"] = cond["voltage_v"], cond["acid_mm"]
    kind = pd.DataFrame({"type": [b.split("_")[1] for b in data["board"]], "sensor": data["sensor"].astype(str),
                         "liquid": cond["electrolyte"]})
    return out.join(pd.get_dummies(kind, dtype=float))


DAMAGE_COLS = ["rule_deposit", "rule_corroded", "dino_deposit", "dino_corroded"]
RIDGE = lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0))


def damage_guesses(train, test, y_train):
    """Fit every damage / conditions model on the training boards; guess the held-out boards.

    Each model is also scored by 5-fold cross-validation on the training boards (whole boards per fold):
    that is how models are compared without touching the held-out boards.
    """
    table = load_conditions()
    f_tr, f_te = features(train, table), features(test, table).reindex(columns=features(train, table).columns,
                                                                       fill_value=0.0)
    f_te = f_te.fillna(f_tr.mean())
    has = f_tr[DAMAGE_COLS].notna().all(axis=1).to_numpy()             # training sensors that were measured
    f_tr = f_tr.fillna(f_tr.mean())                                     # a few sensors miss a voltage
    kind = [c for c in f_tr if c.startswith(("type_", "sensor_"))]
    cond = ["voltage", "acid_mm"] + [c for c in f_tr if c.startswith("liquid_")]
    sets = {"type_sensor": (kind, RIDGE), "colour": (DAMAGE_COLS[:2], RIDGE), "dino": (DAMAGE_COLS[2:], RIDGE),
            "damage_type": (DAMAGE_COLS + kind, make_mlp), "conditions": (cond + kind, make_mlp),
            "damage": (DAMAGE_COLS + cond + kind, make_mlp)}
    short = y_train[has] < np.median(y_train)
    guesses, cv = {}, {}
    for name, (cols, make) in sets.items():
        X = f_tr.loc[has, cols].to_numpy()
        p_cv = cross_val_predict(make(), X, y_train[has], groups=train["fold"][has], cv=GroupKFold(5))
        cv[name] = {"r2": float(r2_score(y_train[has], p_cv)), "auc": K.auc(short, p_cv)}
        guesses[name] = make().fit(X, y_train[has]).predict(f_te[cols].to_numpy())
    # Does damage still track lifetime once the board type is known?  (training boards only)
    within = {}
    for m in ("rule", "dino"):
        total = 10 ** f_tr[f"{m}_deposit"] + 10 ** f_tr[f"{m}_corroded"]
        within[m] = {t: K.spearman(y_train[has & (f_tr[f"type_{t}"] == 1).to_numpy()],
                                   total[has & (f_tr[f"type_{t}"] == 1).to_numpy()].to_numpy())
                     for t in ("01", "04", "07", "10") if f"type_{t}" in f_tr}
        within[m]["all"] = K.spearman(y_train[has], total[has].to_numpy())
    return guesses, {"n_train_measured": int(has.sum()), "cv": cv, "within_type_spearman": within}


def fit_positive_control(train, y_train):
    """Straight line  log10(time to failure) = slope * log10(last current time stamp) + intercept."""
    usable = np.isfinite(train["last_current_ms"]) & (train["last_current_ms"] > 0)
    slope, intercept = np.polyfit(np.log10(train["last_current_ms"][usable]), y_train[usable], 1)
    return float(slope), float(intercept), int(usable.sum())


def positive_control_guesses(test, slope, intercept, fallback):
    usable = np.isfinite(test["last_current_ms"]) & (test["last_current_ms"] > 0)
    guesses = np.full(len(usable), fallback)
    guesses[usable] = slope * np.log10(test["last_current_ms"][usable]) + intercept
    return guesses, usable


def plain(obj):
    """Turn numpy values into plain JSON values; NaN/inf become null."""
    if isinstance(obj, dict):
        return {k: plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, np.ndarray)):
        return [plain(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return round(float(obj), 6) if np.isfinite(obj) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.str_):
        return str(obj)
    return obj


def dump(obj, path):
    """Write JSON with short lists on one line (so the file stays readable); swap in at the end."""
    text = json.dumps(plain(obj), indent=2)
    text = re.sub(r"\[\s+([^\[\]{}]*?)\s+\]", lambda m: "[" + re.sub(r"\s+", " ", m.group(1)) + "]", text)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as fh:
        fh.write(text + "\n")
    os.replace(path + ".tmp", path)


def main():
    train = load_split(TRAIN)                            # no pictures needed: only labels and the leaky time stamp
    test = load_split(EVAL, pixels=PIXELS)
    overlap = sorted(set(train["board"]) & set(test["board"]))
    if overlap:
        sys.exit(f"STOP: boards in both the training and the held-out file: {overlap[:3]}")

    model = joblib.load("build/model/model.joblib")
    with open("build/model/history.json") as fh:
        history = json.load(fh)
    y_train, y_true = np.log10(train["y_ms"]), np.log10(test["y_ms"])
    threshold = float(np.median(y_train))                # "short-lived" = below the TRAINING median
    short = y_true < threshold

    slope, intercept, n_fit = fit_positive_control(train, y_train)
    pos_guess, has_current = positive_control_guesses(test, slope, intercept, float(y_train.mean()))
    guesses = {"model": model.predict(inputs(test["x"], test["sensor"]))}
    damage_info = None
    if os.path.exists(DAMAGE):
        damage, damage_info = damage_guesses(train, test, y_train)
        guesses |= damage
    guesses |= {"dummy": np.full(len(y_true), float(y_train.mean())), "positive_control": pos_guess}

    models = {}
    for name, p in guesses.items():
        fpr, tpr, _ = roc_curve(short, -p)
        ci = K.board_bootstrap_ci(
            test["board"], lambda rows, p=p: {k: v for k, v in K.scores(y_true[rows], p[rows], short[rows]).items()
                                              if k in ("r2", "mae", "auc")}, n_boot=N_BOOT, seed=SEED)
        scores = K.scores(y_true, p, short)
        scores["fold_error"] = 10 ** scores["mae"]       # typical miss as a factor, e.g. 2.0 = off by 2x
        # Confusion matrix (rows: truly short / long; columns: guessed short / long) at the training median.
        table = confusion_matrix(short, p < threshold, labels=[True, False])
        scores["confusion"] = table.tolist()
        scores["accuracy"] = float(np.trace(table) / len(y_true))
        scores["balanced_accuracy"] = float(np.mean(np.diag(table) / table.sum(axis=1).clip(min=1)))
        # Same scores, but only on sensors that HAVE a current file: the fair place to judge the positive control.
        on_subset = K.scores(y_true[has_current], p[has_current], short[has_current])
        models[name] = {"label": LABELS[name], "y_pred": p, "metrics": scores, "ci95": ci,
                        "metrics_current_subset": {k: on_subset[k] for k in ("r2", "mae", "auc")},
                        "roc": {"fpr": fpr, "tpr": tpr}}
    models["positive_control"]["n_with_current_file"] = int(has_current.sum())
    models["positive_control"]["fit"] = {"slope": slope, "intercept": intercept, "n_training_samples": n_fit}

    results = {
        "schema": 2,
        "target": "log10(time to failure, ms) of one sensor",
        "damage": damage_info,
        "data": {
            "n_train_file": int(len(train["y_ms"])), "n_check_set": history["n_val"],
            "n_learned_from": history["n_train"], "n_test": int(len(y_true)),
            "n_boards_train_file": int(len(set(train["board"]))), "n_boards_test": int(len(set(test["board"]))),
            "boards_in_both": len(overlap), "scale": test["scale"], "pixels": PIXELS, "seed": SEED,
            "n_bootstrap": N_BOOT,
            "test_per_sensor": {s: int((test["sensor"] == k).sum()) for k, s in enumerate(("U1", "U2", "U3", "U4"))},
        },
        "training": history,
        "test": {
            "board": test["board"], "sensor": [("U1", "U2", "U3", "U4")[k] for k in test["sensor"]],
            "y_true": y_true, "threshold_log10_ms": threshold,
            "n_short_lived": int(short.sum()), "models": models,
        },
    }
    dump(results, OUT)

    print(f"held-out file: {len(y_true)} sensors from {len(set(test['board']))} boards "
          f"(no board shared with training); short-lived = below {10 ** threshold / 1000:.0f} s, "
          f"{int(short.sum())} of {len(y_true)} sensors")
    print(f"{'':18s} {'R2':>7s} {'MAE':>7s} {'Spearman':>9s} {'AUC':>7s}   (95% interval of R2 and AUC)")
    for name, m in models.items():
        s, ci = m["metrics"], m["ci95"]
        f = lambda v: "   n/a " if v is None else f"{v:7.3f}"
        rng = lambda k: "[%.2f, %.2f]" % tuple(ci[k]) if k in ci else "[n/a]"
        print(f"{name:18s} {f(s['r2'])} {f(s['mae'])} {f(s['spearman'])}  {f(s['auc'])}   R2 {rng('r2')}  AUC {rng('auc')}")
    print(f"only the {int(has_current.sum())} of {len(y_true)} held-out sensors that have a current file:")
    for name, m in models.items():
        s = m["metrics_current_subset"]
        print(f"{name:18s} R2 {s['r2']:7.3f}   MAE {s['mae']:6.3f}   AUC {s['auc'] or float('nan'):6.3f}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
