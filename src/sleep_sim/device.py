"""Connects staging, safety and sound into one control loop."""

from dataclasses import dataclass

import numpy as np

from .audio import ALERT_BEAT, TARGET_BEAT
from .data import STAGES
from .safety import Biometrics, FailSafe, Status

FAULTS = ("none", "sensor failure", "low oxygen", "heart-rate spike")


@dataclass(frozen=True)
class Step:
    """Output of the device for one epoch. A beat of zero means silence."""

    stage: str
    beat_hz: float
    status: Status
    reason: str


def simulate_biometrics(
    stages: np.ndarray, fault: str = "none", start: int = 0, seed: int = 0
) -> list[Biometrics]:
    """Invented heart rate and oxygen values. Sleep-EDF does not contain them."""
    if fault not in FAULTS:
        raise ValueError(f"unknown fault: {fault}")
    rng = np.random.default_rng(seed)
    typical = np.array([66.0, 60.0, 56.0, 52.0, 62.0])
    heart = typical[stages] + rng.normal(0, 1.5, len(stages))
    oxygen = np.minimum(97 + rng.normal(0, 0.5, len(stages)), 100)
    if fault == "sensor failure":
        heart[start:] = np.nan
    elif fault == "low oxygen":
        oxygen[start:] = 84
    elif fault == "heart-rate spike":
        heart[start : start + 1] += 45
    return [Biometrics(float(h), float(o)) for h, o in zip(heart, oxygen, strict=True)]


def run(
    stages: np.ndarray, biometrics: list[Biometrics], wake_up_at: int | None = None
) -> list[Step]:
    """Replay a night. A stage change counts only after two equal epochs."""
    safety, steps = FailSafe(), []
    active = int(stages[0])
    for i, (stage, reading) in enumerate(zip(stages, biometrics, strict=True)):
        if i and stage == stages[i - 1]:
            active = int(stage)
        status = safety.update(reading)
        beat = TARGET_BEAT[STAGES[active]]
        if wake_up_at is not None and i >= wake_up_at:
            beat = ALERT_BEAT
        steps.append(
            Step(STAGES[active], beat if status is Status.RUN else 0.0, status, safety.reason)
        )
    return steps
