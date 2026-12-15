import numpy as np
import pytest

from sleep_sim.device import run, simulate_biometrics
from sleep_sim.safety import Biometrics, FailSafe, Status

STAGES = np.repeat([0, 1, 2, 3, 2, 4], 20)
GOOD = Biometrics(60, 97)


def test_normal_night_never_stops():
    steps = run(STAGES, simulate_biometrics(STAGES))
    assert all(step.status is Status.RUN for step in steps)
    assert {step.beat_hz for step in steps} == {10.0, 6.0, 4.0, 2.0}


def test_single_odd_epoch_does_not_change_the_beat():
    stages = np.array([2, 2, 2, 0, 2, 2])
    assert {s.beat_hz for s in run(stages, simulate_biometrics(stages))} == {4.0}


@pytest.mark.parametrize("fault", ["sensor failure", "low oxygen"])
def test_lasting_fault_ends_in_stop(fault):
    steps = run(STAGES, simulate_biometrics(STAGES, fault, start=50))
    assert steps[49].beat_hz > 0
    assert steps[50].status is Status.HOLD
    assert all(step.beat_hz == 0 for step in steps[50:])
    assert steps[-1].status is Status.STOP


def test_short_spike_only_causes_a_pause():
    steps = run(STAGES, simulate_biometrics(STAGES, "heart-rate spike", start=50))
    assert steps[50].status is Status.HOLD
    assert steps[-1].status is Status.RUN


def test_stop_needs_a_manual_reset():
    safety = FailSafe()
    for _ in range(3):
        safety.update(Biometrics(150, 97))
    assert safety.update(GOOD) is Status.STOP
    safety.reset()
    assert safety.update(GOOD) is Status.RUN


def test_alarm_uses_the_alert_beat_but_not_after_a_stop():
    assert run(STAGES, simulate_biometrics(STAGES), wake_up_at=100)[-1].beat_hz == 20
    steps = run(STAGES, simulate_biometrics(STAGES, "low oxygen", 10), wake_up_at=100)
    assert steps[-1].beat_hz == 0


def test_unknown_fault():
    with pytest.raises(ValueError, match="unknown fault"):
        simulate_biometrics(STAGES, "fire")
