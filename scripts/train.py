"""Train the picture baseline on the training file and save it.  Run:  uv run python scripts/train.py

What this does, in plain words
------------------------------
1. Reads ONLY data/inputs/train.safetensors (the held-out file is never opened here).
2. Fits model.make_mlp() with scikit-learn's own early stopping: it holds back 20% of the
   training sensors as a check set and keeps the epoch where the check set was best.
3. Writes build/model/model.joblib and the training curve build/model/history.json.

Curve units: training = mean squared error of the standardised answer; check set = 1 - R2.
For both, 1.0 = no better than guessing the training average.
"""
import json
import os

import joblib
import numpy as np

from data_io import load_split
from model import ALPHA, HIDDEN, PIXELS, SEED, inputs, make_mlp

OUT_DIR = "build/model"


def main():
    data = load_split("data/inputs/train.safetensors", pixels=PIXELS)
    model = make_mlp(early_stopping=True).fit(inputs(data["x"], data["sensor"]), np.log10(data["y_ms"]))
    mlp = model.regressor_[-1]
    val_loss = [1 - s for s in mlp.validation_scores_]
    history = {"epoch": list(range(1, len(val_loss) + 1)), "train_loss": [2 * v for v in mlp.loss_curve_],
               "val_loss": val_loss, "best_epoch": int(np.argmin(val_loss)) + 1, "best_val_loss": min(val_loss),
               "dummy_val_loss": 1.0, "n_train": round(0.8 * len(data["y_ms"])), "n_val": round(0.2 * len(data["y_ms"])),
               "pixels": PIXELS, "hidden": HIDDEN, "alpha": ALPHA, "epochs": len(val_loss),
               "n_weights": int(sum(w.size for w in mlp.coefs_ + mlp.intercepts_)), "seed": SEED, "scale": data["scale"]}
    print(f"{history['epochs']} epochs; best epoch {history['best_epoch']}: check-set error {min(val_loss):.3f} "
          f"(1.0 = guess the average)")
    os.makedirs(OUT_DIR, exist_ok=True)
    joblib.dump(model, f"{OUT_DIR}/model.joblib")
    json.dump(history, open(f"{OUT_DIR}/history.json", "w"))


if __name__ == "__main__":
    main()
