"""Temperature scaling of binary scores (Guo et al., "On Calibration of Modern Neural Networks", ICML 2017, Sec. 4.2).

Fit the temperature on validation scores and divide the test logits by it.
It changes neither the ranking nor the class at 0.5, only how confident a score is."""

import numpy as np
from scipy.optimize import minimize_scalar


def temperature(*, logits: np.ndarray, labels: np.ndarray) -> float:
    """The T minimizing the binary cross-entropy of `sigmoid(logits / T)`, searched over [0.01, 100]."""
    if len(np.unique(labels)) != 2:
        raise ValueError("temperature needs both classes")
    signed = np.where(labels == 1, logits, -logits).astype(float)
    # Convex in 1 / T.
    fitted = minimize_scalar(
        lambda inverse: np.logaddexp(0, -signed * inverse).mean(),
        bounds=(0.01, 100),
        method="bounded",
        options={"xatol": 1e-6},
    )
    return float(1 / fitted.x)
