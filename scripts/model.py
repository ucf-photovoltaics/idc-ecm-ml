"""The picture baseline: a small neural network from scikit-learn (no hand-written training code).

What this does, in plain words
------------------------------
Each sensor's pristine and exposed pictures are shrunk to PIXELS x PIXELS, flattened, and a 0/1
label for the sensor (U1-U4) is added.  scikit-learn's MLPRegressor (one hidden layer, trained
with its built-in Adam) guesses log10(time to failure in ms).  StandardScaler rescales the
inputs and the answer with the training samples only.

Shrinking every sensor to 32 x 32 throws away the dendrites, so this is now only the BASELINE.
The main model (evaluate.py) measures damage on the full-resolution scans instead
(seg_rule.py, dino_exposed.py) and fits a model on those measured areas.
"""
import numpy as np
from sklearn.compose import TransformedTargetRegressor as TTR
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from split import SEED          # the same seed (5937) as the data split

PIXELS = 32            # each picture is shrunk to PIXELS x PIXELS
HIDDEN = 16            # size of the hidden layer
ALPHA = 1.0            # pull of the weights toward zero (stops it memorising ~300 samples)


def make_mlp(hidden=HIDDEN, alpha=ALPHA, early_stopping=False):
    """Prof. Brown's one-liner: scale inputs, small MLP, scale the answer."""
    mlp = MLPRegressor(hidden_layer_sizes=(hidden,), alpha=alpha, max_iter=2000, early_stopping=early_stopping,
                       validation_fraction=0.2, n_iter_no_change=50, random_state=SEED)
    return TTR(make_pipeline(StandardScaler(), mlp), transformer=StandardScaler())


def inputs(x, sensor):
    """Flatten the pictures [N, 2, P, P] and add the 0/1 sensor label."""
    return np.hstack([x.reshape(len(x), -1), np.eye(4)[sensor]])


def hidden_values(model, X):
    """The hidden-layer numbers of a fitted make_mlp() model (used for the UMAP figure)."""
    scaler, mlp = model.regressor_[0], model.regressor_[-1]
    return np.maximum(scaler.transform(X) @ mlp.coefs_[0] + mlp.intercepts_[0], 0)
