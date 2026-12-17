"""Small exploratory MLP for one already transformed training/assessment split.

The caller handles grouped splitting, training-only scaling and inner-fold tuning.
Only the training labels enter this function. The two starts have equal weight
irrespective of their predictions. No post-hoc calibration or test-time scaling.
"""
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits

GRID = (1.0, 10.0)  # sklearn L2 alpha, selected by pooled inner validation Brier loss
N_STARTS = 2
WIDTH = 8
TOL = 1e-4
MAX_ITER = 1500
MAX_FUN = 15000


def predict(x_train, y_train, x_eval, *, setting, seed):
    """Return mean native class-1 probability and number of convergence warnings.

    Each optimization uses all training rows and a deterministic start. A finite
    nonconverged fit remains in the ensemble and is flagged. Invalid numerical
    results stop the run. The caller should report warnings across all fits.
    """
    if (isinstance(setting, (bool, np.bool_)) or
            not isinstance(setting, (float, int, np.floating, np.integer)) or setting not in GRID):
        raise ValueError("Expected a predefined MLP alpha")
    if (isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer))
            or not 0 <= seed < 2**32):
        raise ValueError("Expected an unsigned 32-bit integer seed")

    x = np.asarray(x_train, dtype=np.float64)
    v = np.asarray(x_eval, dtype=np.float64)
    y = np.asarray(y_train)
    if (x.ndim != 2 or v.ndim != 2 or not x.size or not v.size or x.shape[1] != v.shape[1]
            or not np.isfinite(x).all() or not np.isfinite(v).all()):
        raise ValueError("Expected finite, aligned feature matrices")
    if (y.shape != (len(x),) or not np.isin(y, [0, 1]).all()
            or not (y == 0).any() or not (y == 1).any()):
        raise ValueError("Training labels must be aligned and include both binary classes")

    total = np.zeros(len(v), dtype=np.float64)
    count = 0
    with threadpool_limits(limits=1, user_api="blas"):
        for start in range(N_STARTS):
            net = MLPClassifier(
                hidden_layer_sizes=(WIDTH,), activation="tanh", solver="lbfgs",
                alpha=float(setting), max_iter=MAX_ITER, max_fun=MAX_FUN, tol=TOL,
                random_state=(int(seed) + start) % 2**32, early_stopping=False,
            )
            with warnings.catch_warnings(record=True) as captured:
                warnings.simplefilter("always", ConvergenceWarning)
                net.fit(x, y.astype(np.int64, copy=False))
            for warn in captured:
                if issubclass(warn.category, ConvergenceWarning):
                    count += 1
                else:
                    warnings.warn_explicit(warn.message, warn.category, warn.filename, warn.lineno)
            if not np.array_equal(net.classes_, [0, 1]) or not np.isfinite(net.loss_):
                raise RuntimeError("Invalid MLP training result")
            p = net.predict_proba(v)[:, 1]
            if (p.shape != total.shape or not np.isfinite(p).all() or (p < 0).any()
                    or (p > 1).any()):
                raise RuntimeError("Invalid MLP probabilities")
            total += p
    return total / N_STARTS, count
