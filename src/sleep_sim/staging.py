"""Sleep-stage classification from simple spectral features."""

import numpy as np
from scipy.signal import welch
from sklearn.ensemble import HistGradientBoostingClassifier

BANDS = {
    "delta": (0.5, 4),
    "theta": (4, 8),
    "alpha": (8, 12),
    "sigma": (12, 16),
    "beta": (16, 30),
}
PAST_EPOCHS = 4


def epoch_features(epochs: np.ndarray, rate: float) -> np.ndarray:
    """Band powers, total power and shape of every channel in every epoch."""
    frequency, density = welch(epochs, fs=rate, nperseg=int(4 * rate), axis=-1)
    wide = (frequency >= 0.5) & (frequency < 30)
    total = density[..., wide].sum(axis=-1) + 1e-12
    columns = [np.log(total)]
    for low, high in BANDS.values():
        band = (frequency >= low) & (frequency < high)
        columns.append(np.log(density[..., band].sum(axis=-1) / total + 1e-12))
    columns.append(np.log(epochs.std(axis=-1) + 1e-12))
    slope = np.diff(epochs, axis=-1).std(axis=-1)
    columns.append(np.log(slope / (epochs.std(axis=-1) + 1e-12) + 1e-12))
    return np.concatenate(columns, axis=1)


def add_past(features: np.ndarray, past: int = PAST_EPOCHS) -> np.ndarray:
    """Append the previous epochs and their running mean.

    Only past epochs are used, so the same code could run during the night.
    """
    padded = np.concatenate([np.repeat(features[:1], past, axis=0), features])
    n = len(features)
    previous = [padded[past - k : past - k + n] for k in range(1, past + 1)]
    return np.concatenate([features, previous[0], np.mean(previous, axis=0)], axis=1)


def build_classifier(seed: int = 0) -> HistGradientBoostingClassifier:
    """Gradient-boosted trees. Rare stages get a higher weight."""
    return HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.06,
        l2_regularization=1.0,
        class_weight="balanced",
        random_state=seed,
    )
