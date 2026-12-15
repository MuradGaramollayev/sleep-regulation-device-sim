from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from sleep_sim.data import fetch
from sleep_sim.staging import add_past, epoch_features
from sleep_sim.train import cross_validate

RATE = 100.0


def synthetic_night(seed):
    """Every stage is a sine of a different frequency in noise."""
    rng = np.random.default_rng(seed)
    stages = np.repeat(rng.permutation(5), 12)
    t = np.arange(3000) / RATE
    tone = np.sin(2 * np.pi * np.array([10.0, 6.0, 14.0, 2.0, 20.0])[stages][:, None] * t)
    epochs = 20 * tone[:, None, :] + rng.normal(0, 10, (len(stages), 3, len(t)))
    return add_past(epoch_features(epochs, RATE)), stages


def test_features_find_the_dominant_band():
    t = np.arange(3000) / RATE
    features = epoch_features(np.sin(2 * np.pi * 10 * t)[None, None, :], RATE)[0]
    assert np.argmax(features[1:6]) == 2  # alpha


def test_past_features_do_not_look_ahead():
    features = np.arange(10.0)[:, None]
    changed = features.copy()
    changed[6:] = 99
    assert np.array_equal(add_past(features)[:6], add_past(changed)[:6])


def test_cross_validation_on_synthetic_nights():
    nights = [synthetic_night(seed) for seed in range(4)]
    truth = np.concatenate([stages for _, stages in nights])
    assert (cross_validate(nights, folds=2) == truth).mean() > 0.9


def test_fetch_refuses_unexpected_names(tmp_path):
    with pytest.raises(ValueError, match="unexpected"):
        fetch("../../secret", tmp_path)


def test_dashboard_runs():
    app = AppTest.from_file(Path(__file__).parents[1] / "dashboard.py", default_timeout=30).run()
    assert not app.exception
    app.sidebar.selectbox[0].set_value("low oxygen").run()
    assert not app.exception
    assert "Stopped" in app.error[0].value
