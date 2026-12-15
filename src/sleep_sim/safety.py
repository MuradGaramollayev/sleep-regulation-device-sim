"""Biometric fail-safe: decides whether stimulation may run.

The limits are example values for the simulation, not medical advice.
"""

from dataclasses import dataclass
from enum import Enum

import numpy as np


class Status(Enum):
    """State of the device."""

    RUN = "run"
    HOLD = "hold"  # stimulation off, waits for good data
    STOP = "stop"  # stimulation off until a person resets the device


@dataclass(frozen=True)
class Biometrics:
    """One reading per epoch. NaN means that the sensor gave no value."""

    heart_rate: float
    spo2: float


@dataclass(frozen=True)
class Limits:
    """Range and rate limits."""

    heart_rate: tuple[float, float] = (38.0, 120.0)
    spo2_minimum: float = 88.0
    heart_rate_jump: float = 35.0
    confirm: int = 3
    missing: int = 4
    recover: int = 5


class FailSafe:
    """HOLD on the first bad reading, STOP when the problem is confirmed."""

    def __init__(self, limits: Limits | None = None):
        self.limits = limits or Limits()
        self.status = Status.RUN
        self.reason = ""
        self._out_of_range = self._missing = self._good = 0
        self._last_heart_rate: float | None = None

    def update(self, reading: Biometrics) -> Status:
        """Process one reading."""
        if self.status is Status.STOP:
            return self.status
        problem = self._check(reading)
        if problem:
            self._good = 0
            self.status, self.reason = Status.HOLD, problem
            if self._out_of_range >= self.limits.confirm or self._missing >= self.limits.missing:
                self.status = Status.STOP
        elif self.status is Status.HOLD:
            self._good += 1
            if self._good >= self.limits.recover:
                self.status, self.reason = Status.RUN, ""
        return self.status

    def _check(self, reading: Biometrics) -> str:
        limits = self.limits
        if np.isnan(reading.heart_rate) or np.isnan(reading.spo2):
            self._missing += 1
            return "sensor signal missing"
        self._missing = 0
        previous, self._last_heart_rate = self._last_heart_rate, reading.heart_rate
        low, high = limits.heart_rate
        if not low <= reading.heart_rate <= high or reading.spo2 < limits.spo2_minimum:
            self._out_of_range += 1
            return "value outside the safe range"
        self._out_of_range = 0
        if previous is not None and abs(reading.heart_rate - previous) > limits.heart_rate_jump:
            return "implausible heart-rate jump"
        return ""

    def reset(self) -> None:
        """Manual reset by a person."""
        self.__init__(self.limits)
