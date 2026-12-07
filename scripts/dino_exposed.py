"""Step 3: DINOv2, taught only on CLEAN boards, maps EXPOSED sensors and flags what is not clean.

What this does, in plain words
------------------------------
1. Teaching (clean boards only): on all 16 pristine templates, DINOv2 squares (about 0.07 mm)
   with the stripe-finder's answer key teach a small classifier "finger" vs "substrate"
   (as in dino_teach_pristine.py, now using every template).
2. A library of clean squares: for every board type and sensor, the DINOv2 numbers of the clean
   template's comb squares. "How unusual" a square is = how far its numbers are from the most
   similar clean square in that library (1 - cosine similarity, 0 = identical).
   The cut-off for "flagged" comes from the clean template itself: compare the left half of the
   template's comb with the right half; 99.5% of those clean squares are closer than the cut-off.
3. Each exposed sensor (16 of them: per board type, two short-lived and two long-lived, U1-U4):
     * not flagged -> clean finger or clean substrate, as the classifier says, sharpened per pixel
                      with the pixel's colour (as in dino_teach_pristine.py); the flags are not
                      smoothed, so small damage stays visible;
     * flagged     -> damage. Whether it sits in a gap ("deposit in gap") or on a finger
                      ("corroded finger") comes from where the stripe-finder puts the fingers,
                      because damage hides what is underneath.
4. The same sensors are also mapped by the colour rule (seg_rule.py), side by side.
5. The two methods COMBINED: one picture per sensor showing, on a grey copy of the photo,
     red   = both methods call it damage (the surest damage),
     green = only the colour rule calls it damage,
     blue  = only DINOv2 calls it damage.
   and a cleaner version in the class-map colours: yellow substrate, black clean finger, and red
   only where BOTH methods call it damage.
   The numbers are kept four ways (colour rule, DINOv2, "both agree", "either one"), so the
   time-to-failure step can test which damage number predicts lifetime best on held-out boards.
6. Numbers that do not depend on the flag cut-off, so the cut-off can be changed later WITHOUT
   re-running DINOv2: the average "how unusual" in the gaps and on the fingers, and the DINOv2
   damage shares at a stricter (1.5 x) and a looser (0.75 x) cut-off.

Output (build/dino_exposed/, which git ignores):
  maps.png       photo | colour rule | DINOv2 (taught on clean boards) | both combined | both agree (red on
                 the class map), for the 16 sensors
  unusual.png    how unusual each square is (DINOv2), the raw signal behind the flags
  results.json   damage shares per sensor from both methods, cut-offs, timings

Needs seg_common.py, seg_rule.py, dino_pristine.py and dino_teach_pristine.py next to it, and the
database from a finished `just` (for the list of sensors and their times to failure).
Add --all at the end to do every sensor with a time to failure (about 3.5 hours; it saves after every
sensor in all_sensors.json and carries on from there if stopped). The figures still show the 16.
Run (in WSL, from the repo folder):
  podman run --rm -v "$PWD":/work -w /work -e TORCH_HOME=/work/build/torch \\
      $(podman build -q .) uv run python scripts/dino_exposed.py
"""
import json
import os
import sys
import time

import cv2
import numpy as np

from crop_sensors import crop_sensors
from dino_pristine import BOARD_TYPES, TEMPLATE, DINOv2, describe, work_picture
from dino_teach_pristine import answer_key, pixel_map, square_answers, teach, teach_sharpener
from make_tensors import SENSORS
from seg_common import CLASS_COLOURS, CLASS_NAMES, rule_size, shrink
from seg_rule import classify as rule_classify, comb_box, lab, stripes, template_reference

OUT = "build/dino_exposed"
MODEL = "dinov2_vits14_reg"
PER_TYPE = (0.1, 0.35, 0.75, 0.95)   # which sensors: these quantiles of time to failure, per board type
CUT_PERCENTILE = 99.5
CUT_MIN = 0.20                       # flag only above at least this: comparing halves of ONE clean scan misses the
                                     # normal difference between two scans; on the type 4 templates the halves were so
                                     # alike (0.10-0.13) that clean-looking exposed sensors were flagged
LIBRARY_STEP = 2                     # use every 2nd clean square in the library (plenty, and faster)
RGB = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in CLASS_COLOURS], np.uint8)
# colours of the combined picture: (name, colour) for both / colour rule only / DINOv2 only
AGREE = [("both methods", (230, 30, 30)), ("colour rule only", (0, 200, 90)), ("DINOv2 only", (60, 120, 255))]
DAMAGE = (2, 3)                      # class numbers that mean damage: deposit in gap, corroded finger


def unit(x):
    x = x.astype(np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-6)


def nearest_distance(queries, library, chunk=4096):
    """1 - cosine similarity to the most similar library square, for every query square."""
    out = np.empty(len(queries), np.float32)
    for i in range(0, len(queries), chunk):
        out[i:i + chunk] = 1.0 - (queries[i:i + chunk] @ library.T).max(1)
    return out


def comb_squares(box_px, shape_px, rows, cols):
    """The rule-grid comb box, converted to DINOv2 square indices."""
    t, b, l, r = box_px
    h, w = shape_px[:2]
    return int(np.ceil(t / h * rows)), int(b / h * rows), int(np.ceil(l / w * cols)), int(r / w * cols)


def shares(damage, use, finger):
    """Share of the gap area and of the finger area that is damaged (edge pixels left out)."""
    gap_n, fin_n = max(1, np.sum(use & ~finger)), max(1, np.sum(use & finger))
    return {"deposit": float(np.sum(damage & use & ~finger) / gap_n),
            "corroded": float(np.sum(damage & use & finger) / fin_n)}


def combined_picture(bgr, rule_damage, dino_damage):
    """Grey copy of the photo with damage painted on: red both, green colour only, blue DINOv2 only."""
    grey = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    out = np.repeat((0.35 * grey + 60).astype(np.uint8)[..., None], 3, axis=2)   # dimmed, so colours stand out
    for mask, (_, colour) in zip((rule_damage & dino_damage, rule_damage & ~dino_damage, ~rule_damage & dino_damage), AGREE):
        out[mask] = colour
    return out


def agree_picture(finger, outside, both_damage):
    """Class-map colours (yellow substrate, black clean finger, grey outside) with red where both methods agree."""
    out = np.where(finger[..., None], RGB[1], RGB[0]).astype(np.uint8)
    out[outside] = RGB[4]
    out[both_damage] = AGREE[0][1]
    return out


def pick(samples):
    chosen = []
    for bt in BOARD_TYPES:
        pool = sorted({(s["ttf_ms"], s["board_id"], s["sensor"]): s for s in samples
                       if s["board_type"] == bt and s["run_number"] == 1}.items())
        pool = [s for _, s in pool]
        used = set()
        for j, q in enumerate(PER_TYPE):
            i = int(round(q * (len(pool) - 1)))
            want = SENSORS[j % 4]                       # spread over U1-U4
            order = sorted(range(len(pool)), key=lambda k: (abs(k - i), pool[k]["sensor"] != want))
            for k in order:
                if pool[k]["board_id"] not in used and pool[k]["sensor"] == want:
                    used.add(pool[k]["board_id"])
                    chosen.append(pool[k])
                    break
    return chosen


def figures(rows_out, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    fig, axes = plt.subplots(len(rows_out), 5, figsize=(21, 1.9 * len(rows_out)), squeeze=False)
    fig2, axes2 = plt.subplots(len(rows_out), 2, figsize=(9, 1.9 * len(rows_out)), squeeze=False)
    for i, h in enumerate(rows_out):
        t, b, l, r = h["box"]
        y0, x0 = t + (b - t) // 3, l + (r - l) // 3
        sl = (slice(y0, y0 + min(150, b - y0)), slice(x0, x0 + min(380, r - x0)))
        head = f"{h['board_id']} {h['sensor']} (type {h['board_type']}), failed after {h['ttf_s']:.0f} s"
        panels = [(cv2.cvtColor(h["bgr"][sl], cv2.COLOR_BGR2RGB), head),
                  (RGB[h["rule"][sl]], f"colour rule: deposit {100 * h['rule_shares']['deposit']:.1f}%, corroded {100 * h['rule_shares']['corroded']:.1f}%"),
                  (RGB[h["dino"][sl]], f"DINOv2 (taught on clean): deposit {100 * h['dino_shares']['deposit']:.1f}%, corroded {100 * h['dino_shares']['corroded']:.1f}%"),
                  (h["combined"][sl], "combined: red both, green colour only, blue DINOv2 only"),
                  (h["agree"][sl], f"both agree (red): deposit {100 * h['both_shares']['deposit']:.1f}%, corroded {100 * h['both_shares']['corroded']:.1f}%")]
        for ax, (img, title) in zip(axes[i], panels):
            ax.imshow(img, interpolation="nearest")
            ax.set_title(title, fontsize=8, loc="left")
            ax.set_xticks([]); ax.set_yticks([])
        axes2[i, 0].imshow(panels[0][0]); axes2[i, 0].set_title(head, fontsize=8, loc="left")
        im = axes2[i, 1].imshow(h["unusual"][sl], cmap="magma", vmin=0, vmax=2 * h["cut"])
        axes2[i, 1].set_title(f"how unusual (DINOv2); flagged above {h['cut']:.3f}", fontsize=8, loc="left")
        for ax in axes2[i]:
            ax.set_xticks([]); ax.set_yticks([])
    fig.legend(handles=[Patch(color=RGB[k] / 255, label=CLASS_NAMES[k]) for k in range(4)]
               + [Patch(color=np.array(c) / 255, label=f"combined: {n}") for n, c in AGREE],
               loc="lower center", ncol=7, fontsize=9)
    fig.suptitle("Exposed sensors: photo | colour rule | DINOv2 taught only on clean boards | both combined | where both agree", fontsize=10)
    fig.tight_layout(rect=(0, 0.02, 1, 0.985)); fig.savefig(os.path.join(out, "maps.png"), dpi=100)
    fig2.suptitle("How unusual each square looks to DINOv2 compared with the clean template (bright = unusual)", fontsize=10)
    fig2.tight_layout(rect=(0, 0, 1, 0.985)); fig2.savefig(os.path.join(out, "unusual.png"), dpi=100)
    plt.close("all")


def run(samples, model, repo_root=".", out=OUT, all_sensors=False):
    os.makedirs(out, exist_ok=True)
    start = time.time()
    # 1-2. clean templates: answer key, DINOv2 squares, library, cut-off
    items, library, cuts, refs = {}, {}, {}, {}
    for bt in BOARD_TYPES:
        crops, _ = crop_sensors(os.path.join(repo_root, TEMPLATE.format(t=bt)), bt)
        for sensor in SENSORS:
            bgr = shrink(crops[sensor], rule_size(sensor))
            refs[bt, sensor] = template_reference(bgr, sensor, bt)
            key, box = answer_key(bgr, sensor, bt)
            feats = describe(model, work_picture(crops[sensor], sensor))
            rows, cols = feats.shape[:2]
            items[f"type{bt:02d}_{sensor}"] = dict(dino=feats.astype(np.float16), ans=square_answers(key, rows, cols),
                                                   key=key, bgr=bgr, box=box, board_type=bt)
            t, b, l, r = comb_squares(box, bgr.shape, rows, cols)
            comb = unit(feats[t:b, l:r])
            half = (r - l) // 2
            left, right = comb[:, :half].reshape(-1, comb.shape[-1]), comb[:, half:].reshape(-1, comb.shape[-1])
            cuts[bt, sensor] = max(CUT_MIN, float(np.percentile(nearest_distance(left[::LIBRARY_STEP], right[::LIBRARY_STEP]), CUT_PERCENTILE)))
            library[bt, sensor] = comb.reshape(-1, comb.shape[-1])[::LIBRARY_STEP]
            print(f"  template type {bt:2d} {sensor} ready, flag cut-off {cuts[bt, sensor]:.3f} ({time.time() - start:.0f} s)", flush=True)
    clf, C = teach(items, "dino", list(items))
    sharpeners = {bt: teach_sharpener(items, [n for n in items if items[n]["board_type"] == bt], clf) for bt in BOARD_TYPES}
    print(f"classifier taught on all 16 templates (setting C={C}), sharpening step taught per board type", flush=True)
    del items
    # 3-4. exposed sensors
    rows_out, shown = [], {(s["board_id"], s["sensor"]) for s in pick(samples)}
    if all_sensors:            # every sensor with a time to failure, one picture per board and sensor
        chosen = sorted({(s["board_id"], s["sensor"]): s for s in samples}.values(), key=lambda s: (s["board_id"], s["sensor"]))
    else:
        chosen = pick(samples)
    partial = os.path.join(out, "all_sensors.json")
    done = {}
    if all_sensors and os.path.exists(partial):          # carry on where a stopped run left off
        with open(partial) as f:
            done = {(d["board_id"], d["sensor"]): d for d in json.load(f)["sensors"]
                    if "dino_unusual" in d}           # older runs lack the newer numbers: redo those
        print(f"  {len(done)} sensors already done, carrying on", flush=True)
    for n, s in enumerate(chosen, 1):
        if (s["board_id"], s["sensor"]) in done and (s["board_id"], s["sensor"]) not in shown:
            continue
        bt, sensor = s["board_type"], s["sensor"]
        crop = crop_sensors(os.path.join(repo_root, s["exposed_path"]), bt)[0][sensor]
        bgr = shrink(crop, rule_size(sensor))
        rule_map, rule_numbers = rule_classify(bgr, sensor, refs[bt, sensor])
        L = lab(bgr)
        box = comb_box(sensor, L.shape)
        finger, edge, _ = stripes(L, box, refs[bt, sensor])
        feats = describe(model, work_picture(crop, sensor))
        rows, cols, d = feats.shape
        unusual_sq = nearest_distance(unit(feats.reshape(-1, d)), library[bt, sensor]).reshape(rows, cols)
        h, w = L.shape[:2]
        here = dict(dino=feats, ans=np.zeros((rows, cols)), key=np.zeros((h, w), np.uint8), bgr=bgr, box=box)
        clean_px = pixel_map(clf, here, sharpeners[bt])          # clean finger / substrate, per pixel
        unusual = cv2.resize(unusual_sq, (w, h), interpolation=cv2.INTER_LINEAR)
        t, b, l, r = box
        dino_map = np.full((h, w), 4, np.uint8)
        inner = (slice(t, b), slice(l, r))
        flagged = unusual[inner] > cuts[bt, sensor]
        dino_map[inner] = np.where(flagged, np.where(finger[inner], 3, 2), clean_px[inner])
        use = ~edge[inner]
        rule_damage = np.isin(rule_map[inner], DAMAGE)            # what the colour rule calls damage
        dino_shares = shares(flagged, use, finger[inner])
        row = dict(board_id=s["board_id"], sensor=sensor, board_type=bt, ttf_s=s["ttf_ms"] / 1000,
                   rule_shares={"deposit": rule_numbers["deposit"], "corroded": rule_numbers["corroded"]},
                   dino_shares=dino_shares,
                   both_shares=shares(rule_damage & flagged, use, finger[inner]),
                   either_shares=shares(rule_damage | flagged, use, finger[inner]),
                   dino_unusual={"gap": float(unusual[inner][use & ~finger[inner]].mean()),
                                 "finger": float(unusual[inner][use & finger[inner]].mean()),
                                 "cut": cuts[bt, sensor]},
                   dino_shares_strict=shares(unusual[inner] > 1.5 * cuts[bt, sensor], use, finger[inner]),
                   dino_shares_loose=shares(unusual[inner] > 0.75 * cuts[bt, sensor], use, finger[inner]))
        if (s["board_id"], sensor) in shown:
            rule_full, dino_full = np.zeros((h, w), bool), np.zeros((h, w), bool)
            rule_full[inner], dino_full[inner] = rule_damage, flagged
            outside = np.ones((h, w), bool)
            outside[inner] = False
            rows_out.append(dict(row, box=box, bgr=bgr, rule=rule_map, dino=dino_map, unusual=unusual, cut=cuts[bt, sensor],
                                 combined=combined_picture(bgr, rule_full, dino_full),
                                 agree=agree_picture(finger, outside, rule_full & dino_full)))
        if all_sensors:
            done[s["board_id"], sensor] = row
            with open(partial + ".tmp", "w") as f:
                json.dump({"model": MODEL, "cut_min": CUT_MIN, "sensors": list(done.values())}, f)
            os.replace(partial + ".tmp", partial)
        print(f"  exposed {n}/{len(chosen)} {s['board_id']} {sensor}: DINOv2 deposit {100 * dino_shares['deposit']:.1f}%, corroded "
              f"{100 * dino_shares['corroded']:.1f}% | colour rule {100 * rule_numbers['deposit']:.1f}%, "
              f"{100 * rule_numbers['corroded']:.1f}% | both {100 * row['both_shares']['deposit']:.1f}%, "
              f"{100 * row['both_shares']['corroded']:.1f}% ({time.time() - start:.0f} s)", flush=True)
    result = {"model": MODEL, "classifier_C": C, "flag_cutoffs": {f"type{k[0]:02d}_{k[1]}": v for k, v in cuts.items()},
              "sensors": [{k: h[k] for k in ("board_id", "sensor", "board_type", "ttf_s", "rule_shares", "dino_shares",
                                             "both_shares", "either_shares", "dino_unusual", "dino_shares_strict",
                                             "dino_shares_loose")} for h in rows_out]}
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(result, f, indent=1)
    if rows_out:
        figures(rows_out, out)
    return result


def main():
    import duckdb
    from samples import load_samples
    con = duckdb.connect("build/idc.duckdb", read_only=True)
    samples = load_samples(con)
    print(f"loading {MODEL} ...", flush=True)
    all_sensors = "--all" in sys.argv
    run(samples, DINOv2(MODEL), all_sensors=all_sensors)
    print(f"done: open {OUT}/maps.png, unusual.png and results.json"
          + (f"; every sensor's numbers are in {OUT}/all_sensors.json" if all_sensors else ""))


if __name__ == "__main__":
    sys.exit(main())
