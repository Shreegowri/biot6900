"""Phase 4B nested refits with the established Phase 4 training procedure."""
import numpy as np


ABLATIONS = ("A1", "A2", "A3", "A4", "A5", "A6")
VARIANTS = ("M1", "M2", "M3") + ABLATIONS


def fit(raw, y, group, w, tr, te, inner, family, variant, seed, mult=None):
    """Return the probability in test-position order and the complete training audit.

    The caller supplies identical training, evaluation and inner assignments across
    variants. The only variant-dependent input to fit_fold is the score list.
    """
    # Import in the calling worker after it has configured its numerical libraries.
    from phase4 import models

    if variant not in VARIANTS:
        raise ValueError("Unexpected Phase 4B input set")
    n = len(raw)
    tr, te = models._indices(tr, n), models._indices(te, n)
    labels, groups = np.asarray(y), np.asarray(group)
    if labels.shape != (n,) or groups.shape != (n,):
        raise ValueError("Misaligned labels or groups")
    if mult is not None:
        mult = np.asarray(mult)
        if mult.shape != (n,):
            raise ValueError("Expected one frequency for every original row")
        _, first, inverse = np.unique(groups, return_index=True, return_inverse=True)
        if not np.array_equal(mult, mult[first[inverse]]):
            raise ValueError("Bootstrap frequencies must be identical within each group")

    # Copy only training labels. This also masks excluded rows in partial-training runs.
    y_train = labels[tr]
    if not np.isin(y_train, (0, 1)).all() or np.intersect1d(tr, te).size:
        raise ValueError("Nonbinary training outcome or overlapping assessment rows")
    masked = np.full(n, -1, dtype=int)
    masked[tr] = y_train
    prediction, _, info = models.fit_fold(
        raw, masked, groups, w, tr, te, inner, family, variant, seed,
        calibrate=False, multiplicity=mult)
    if (prediction.shape != (len(te),) or not np.isfinite(prediction).all()
            or (prediction < 0).any() or (prediction > 1).any()):
        raise ValueError("Invalid held-out probabilities")
    return prediction, info
