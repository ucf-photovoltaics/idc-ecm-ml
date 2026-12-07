"""Scores: thin wrappers around scikit-learn and SciPy, plus the board bootstrap.

  scores()  R2, MAE, RMSE, Spearman and AUC for one set of guesses.  AUC asks "is this sensor
            short-lived?" (positive = short-lived; a LOWER guessed time = more likely short-lived).
  board_bootstrap_ci()  an honest error bar: sensors on one board are linked, so whole BOARDS
            are re-drawn with replacement many times; the middle 95% of the scores is the interval.
"""
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score, root_mean_squared_error


def spearman(y, p):
    """Rank correlation; None when either side is constant (order undefined)."""
    return None if np.ptp(y) == 0 or np.ptp(p) == 0 else float(spearmanr(y, p)[0])


def auc(short, guess):
    return float(roc_auc_score(short, -np.asarray(guess))) if 0 < np.sum(short) < len(short) else None


def scores(y, p, short):
    return {"r2": float(r2_score(y, p)), "mae": float(mean_absolute_error(y, p)),
            "rmse": float(root_mean_squared_error(y, p)), "spearman": spearman(y, p), "auc": auc(short, p)}


def board_bootstrap_ci(boards, score_fn, n_boot=1000, seed=0):
    """95% interval of every number score_fn(rows) returns, re-drawing whole boards."""
    boards = np.asarray(boards)
    names = np.unique(boards)
    members = [np.flatnonzero(boards == b) for b in names]
    rng, draws = np.random.default_rng(seed), {}
    for _ in range(n_boot):
        rows = np.concatenate([members[i] for i in rng.integers(0, len(names), len(names))])
        for key, value in score_fn(rows).items():
            if value is not None and np.isfinite(value):
                draws.setdefault(key, []).append(value)
    return {k: np.percentile(v, [2.5, 97.5]).tolist() for k, v in draws.items() if len(v) >= n_boot // 2}
