"""Turn the result files into LaTeX "number macros".  Run with:  uv run python scripts/make_report.py

What this does, in plain words
------------------------------
The report (report/report.tex) never contains a typed-in result.  Instead it uses names like
\\AucModel or \\NTest, and THIS script writes build/report/numbers.tex, which says what each
name stands for, using the current result files:
    results/results.json    held-out scores (evaluate.py)
    results/analysis.json   UMAP and attribution settings (analyze.py)
    results/explore.json    data-exploration numbers (explore.py)
    results/dino/scores.json  DINOv2 / colour check on the clean templates (dino_teach_pristine.py)
So when the data change and the analysis re-runs, the report text and tables update by themselves.

Names are letters only (LaTeX does not allow digits in names).  Pattern:
    \\Rsq / \\Mae / \\Rho / \\Auc / \\Fold / \\BalAcc  +  Damage | Dino | Colour | Type | Model | Dummy | Pos
    (+ Int for a 95% interval)
    \\RsqSub...  the same, scored only on sensors that have a current file
    \\RhoVoltage, \\RhoAcid, \\RhoChanged, \\RhoDarkening   rank correlations with log10 time to failure (training data)
    \\MedianThreeV, \\MedianFiveV, \\MedianDI, \\MedianAdipic, \\MedianSuccinic   median time to failure in s (training data)
plus counts such as \\NTest, \\NBoardsTest, \\BestEpoch.  \\metricstable and \\subsettable are
ready-made tables.  The full list is in build/report/numbers.tex after a build.
"""
import json
import os

RESULTS, ANALYSIS, EXPLORE = "results/results.json", "results/analysis.json", "results/explore.json"
PRISTINE = "results/dino/scores.json"
OUT = "build/report/numbers.tex"
SUFFIX = {"damage": "Damage", "conditions": "Cond", "damage_type": "DamageType", "dino": "Dino", "colour": "Colour",
          "type_sensor": "Type", "model": "Model", "dummy": "Dummy", "positive_control": "Pos"}
NAMES = {"damage": "damage + test conditions (MLP)", "conditions": "test conditions only, forecast (MLP)",
         "damage_type": "damage + board type (MLP)", "dino": "damage, DINOv2 only",
         "colour": "damage, colour rule only", "type_sensor": "board type + sensor only",
         "model": "picture baseline (32x32, MLP)", "dummy": "dummy (negative control)",
         "positive_control": "current time stamp (positive control)"}


def tex_escape(s):
    for a, b in (("\\", "\\textbackslash{}"), ("&", "\\&"), ("%", "\\%"), ("_", "\\_"), ("#", "\\#"), ("$", "\\$")):
        s = s.replace(a, b)
    return s


def num(v, digits=2):
    """A number as LaTeX text; negatives get a real minus sign; None becomes n/a."""
    if v is None:
        return "n/a"
    text = f"{abs(v):.{digits}f}"
    return f"$-${text}" if v < 0 and float(text) != 0 else text


def signed(v, digits=2):
    """Like num(), but positive numbers get a + sign (for correlations)."""
    if v is None:
        return "n/a"
    return num(v, digits) if v < 0 else f"+{v:.{digits}f}"


def interval(ci, key, digits=2):
    if key not in ci:
        return "n/a"
    lo, hi = ci[key]
    return f"[{num(lo, digits)}, {num(hi, digits)}]"


def seconds(v):
    return "n/a" if v is None else f"{v:.0f}"


def define(name, value):
    return f"\\newcommand{{\\{name}}}{{{value}}}"


def main():
    with open(RESULTS) as fh:
        r = json.load(fh)
    with open(ANALYSIS) as fh:
        a = json.load(fh)
    with open(EXPLORE) as fh:
        e = json.load(fh)
    d, tr, t = r["data"], r["training"], r["test"]
    lines = ["% Written by scripts/make_report.py from results/*.json - do not edit by hand."]
    add = lambda name, value: lines.append(define(name, value))

    # Data, split and training.
    for name, value in {
        "NTrainFile": d["n_train_file"], "NLearned": d["n_learned_from"], "NCheck": d["n_check_set"],
        "NTest": d["n_test"], "NBoardsTrain": d["n_boards_train_file"], "NBoardsTest": d["n_boards_test"],
        "NBoardsShared": d["boards_in_both"], "Scale": d["scale"], "Pixels": d["pixels"], "Seed": d["seed"],
        "NBoot": d["n_bootstrap"], "NShort": t["n_short_lived"],
        "NAll": d["n_train_file"] + d["n_test"], "NBoardsAll": d["n_boards_train_file"] + d["n_boards_test"],
        "ThresholdSeconds": f"{10 ** t['threshold_log10_ms'] / 1000:.0f}",
        "NWithCurrent": t["models"]["positive_control"]["n_with_current_file"],
        "BestEpoch": tr["best_epoch"], "Epochs": tr["epochs"], "Hidden": tr["hidden"], "NWeights": tr["n_weights"],
        "Alpha": tr["alpha"],
        "BestValLoss": num(tr["best_val_loss"], 2), "DummyValLoss": num(tr["dummy_val_loss"], 2),
        "FinalTrainLoss": num(tr["train_loss"][-1], 2),
        "PerSensor": ", ".join(f"{k}: {v}" for k, v in d["test_per_sensor"].items()),
    }.items():
        add(name, value)

    # Held-out scores of every model.
    SUFFIX_HERE = {k: v for k, v in SUFFIX.items() if k in t["models"]}
    for key, suffix in SUFFIX_HERE.items():
        m, ci, sub = t["models"][key]["metrics"], t["models"][key]["ci95"], t["models"][key]["metrics_current_subset"]
        add("Rsq" + suffix, num(m["r2"]))
        add("Mae" + suffix, num(m["mae"]))
        add("Rho" + suffix, num(m["spearman"]))
        add("Auc" + suffix, num(m["auc"]))
        add("Fold" + suffix, f"{m['fold_error']:.1f}$\\times$")
        add("BalAcc" + suffix, num(m["balanced_accuracy"]))
        add("Acc" + suffix, num(m["accuracy"]))
        add("RsqInt" + suffix, interval(ci, "r2"))
        add("AucInt" + suffix, interval(ci, "auc"))
        add("RsqSub" + suffix, num(sub["r2"]))
        add("MaeSub" + suffix, num(sub["mae"]))
        add("AucSub" + suffix, num(sub["auc"]))
        cv = (r.get("damage") or {}).get("cv", {}).get(key)
        add("CvRsq" + suffix, num(cv["r2"]) if cv else "--")

    main_model = "damage" if "damage" in t["models"] else "model"
    auc_ci, r2_ci = t["models"][main_model]["ci95"].get("auc"), t["models"][main_model]["ci95"].get("r2")
    if auc_ci is None:
        verdict = "The interval for the damage model's AUC could not be computed."
    elif auc_ci[0] > 0.5:
        verdict = "The 95\\% interval for the damage model's AUC lies above 0.5 (the dummy's value)"
        verdict += (", and so does its $R^2$ interval above 0." if r2_ci and r2_ci[0] > 0 else
                    ", but its $R^2$ interval still includes 0.")
    else:
        verdict = "The 95\\% interval for the damage model's AUC includes 0.5 (the dummy's value)."
    add("AucVerdict", verdict)

    cvs = (r.get("damage") or {}).get("cv", {})
    rows = [f"{tex_escape(NAMES[k])} & {num(cvs[k]['r2']) if k in cvs else '--'} & "
            f"{num(t['models'][k]['metrics']['r2'])} {interval(t['models'][k]['ci95'], 'r2')} & "
            f"{t['models'][k]['metrics']['fold_error']:.1f}$\\times$ & "
            f"{num(t['models'][k]['metrics']['auc'])} {interval(t['models'][k]['ci95'], 'auc')} & "
            f"{num(t['models'][k]['metrics']['balanced_accuracy'])} \\\\" for k in SUFFIX_HERE]
    add("metricstable", "\\begin{tabular}{lccccc}\\toprule\n & CV $R^2$ & $R^2$ [95\\% interval] & typical miss & AUC [95\\% interval]"
        " & bal.\\ acc. \\\\\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}")
    rows = [f"{tex_escape(NAMES[k])} & {num(t['models'][k]['metrics_current_subset']['r2'])} & "
            f"{num(t['models'][k]['metrics_current_subset']['mae'], 3)} & {num(t['models'][k]['metrics_current_subset']['auc'])} \\\\"
            for k in SUFFIX_HERE]
    add("subsettable", "\\begin{tabular}{lccc}\\toprule\n & $R^2$ & MAE (log$_{10}$ ms) & AUC \\\\\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\\end{tabular}")

    # Data exploration (training data only).
    rho, med = e["spearman_with_log_ttf"], e["median_ttf_s"]
    for name, value in {
        "NExplore": e["n_samples"], "NBoardsExplore": e["n_boards"], "ExplorePixels": e["pixels"],
        "ChangeLevel": e["change_level"],
        "RhoVoltage": signed(rho["voltage_v"]), "RhoAcid": signed(rho["acid_mm"]),
        "RhoChanged": signed(rho["changed_pct"]), "RhoDarkening": signed(rho["darkening"]),
        "MedianThreeV": seconds(med["3V"]), "MedianFiveV": seconds(med["5V"]),
        "MedianDI": seconds(med["DI water"]), "MedianAdipic": seconds(med["Adipic"]),
        "MedianSuccinic": seconds(med["Succinic"]),
        "NDI": e["count"]["DI water"], "NAdipic": e["count"]["Adipic"], "NSuccinic": e["count"]["Succinic"],
    }.items():
        add(name, value)

    # Two sentences for the discussion prompts that depend on which way the data point.
    if med["3V"] is not None and med["5V"] is not None and med["5V"] > med["3V"]:
        add("VoltageNote", f"In the training data 5\\,V sensors lasted longer (median {seconds(med['5V'])}\\,s) than 3\\,V "
            f"ones ({seconds(med['3V'])}\\,s), the opposite of what a higher bias should do, so voltage probably travels "
            "together with the liquid or the test campaign.")
    else:
        add("VoltageNote", f"In the training data 5\\,V sensors failed sooner (median {seconds(med['5V'])}\\,s) than 3\\,V "
            f"ones ({seconds(med['3V'])}\\,s), as a higher bias should make them; check whether the model has simply "
            "learned the voltage.")
    more = rho["changed_pct"] is not None and rho["changed_pct"] > 0
    add("ChangeNote", ("Longer-lived sensors show \\emph{more} change from the template" if more else
                       "Longer-lived sensors show \\emph{less} change from the template")
        + f" ($\\rho$ = {signed(rho['changed_pct'])}).")

    # Measured damage: how many sensors, and does it track lifetime within one board type (training boards)?
    dm = r.get("damage") or {}
    if dm:
        add("NDamageTrain", dm["n_train_measured"])
        w = dm["within_type_spearman"]
        for m, name in (("rule", "Colour"), ("dino", "Dino")):
            for tkey, tname in (("01", "One"), ("04", "Four"), ("07", "Seven"), ("10", "Ten"), ("all", "All")):
                add(f"RhoDamage{name}{tname}", signed(w[m].get(tkey)))

    # DINOv2 vs colour on the clean templates (each template checked by a classifier taught on the others).
    if os.path.exists(PRISTINE):
        with open(PRISTINE) as fh:
            p = json.load(fh)
        rot = p["rotation"]
        pct = lambda v: f"{100 * v:.1f}"
        dino = [v["dino"]["balanced"] for v in rot.values()]
        colour = [v["colour"]["balanced"] for v in rot.values()]
        gold10 = [v["colour"]["balanced"] for k, v in rot.items() if k.startswith("type10")]
        pix = [v["balanced"] for v in p["rotation_pixel"].values()]
        for name, value in {"PristineDinoMin": pct(min(dino)), "PristineDinoMax": pct(max(dino)),
                            "PristineColourMin": pct(min(colour)), "PristineColourMax": pct(max(colour)),
                            "PristineColourTenMin": pct(min(gold10)), "PristineColourTenMax": pct(max(gold10)),
                            "PristinePixelMin": pct(min(pix)), "NTemplates": len(rot)}.items():
            add(name, value)
        for tkey, tname in (("type01", "One"), ("type04", "Four"), ("type07", "Seven"), ("type10", "Ten")):
            add(f"LotoDino{tname}", pct(p["leave_one_type_out"][tkey]["dino"]))
            add(f"LotoColour{tname}", pct(p["leave_one_type_out"][tkey]["colour"]))

    # Interpretation settings.
    u, at = a["umap"], a["attribution"]
    for name, value in {
        "UmapNeighbours": u["n_neighbours"], "UmapMinDist": u["min_dist"], "UmapNFeatures": u["n_features"],
        "UmapFeatures": tex_escape(u["features"]), "NUmap": len(u["points"]["x"]),
        "Patch": at["patch"], "PatchStep": at["step"], "NAttribution": len(at["examples"]),
    }.items():
        add(name, value)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT + ".tmp", "w") as fh:
        fh.write("\n".join(lines) + "\n")
    os.replace(OUT + ".tmp", OUT)
    print(f"wrote {OUT} ({len(lines) - 1} macros)")


if __name__ == "__main__":
    main()
