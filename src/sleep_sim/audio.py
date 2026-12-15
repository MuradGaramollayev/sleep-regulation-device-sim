"""Binaural-beat generator.

Each ear gets a pure tone. The two tones differ by the beat frequency.
"""

import wave
from pathlib import Path
from typing import BinaryIO

import numpy as np

SAMPLE_RATE = 44_100

#: Beat frequency in Hz for each stage, from the concept in the paper:
#: alpha while awake and calm, theta when falling asleep, delta in deep sleep.
TARGET_BEAT = {"Wake": 10.0, "N1": 6.0, "N2": 4.0, "N3": 2.0, "REM": 6.0}
ALERT_BEAT = 20.0  # beta, used to wake the user
MAX_AMPLITUDE = 0.2


def binaural(
    beat_hz: float,
    seconds: float,
    carrier_hz: float = 200.0,
    amplitude: float = 0.1,
    fade_seconds: float = 0.5,
) -> np.ndarray:
    """Stereo signal in [-1, 1] with the shape (samples, 2)."""
    if not 0 < beat_hz <= 40:
        raise ValueError("beat frequency must be between 0 and 40 Hz")
    if not 0 <= amplitude <= MAX_AMPLITUDE:
        raise ValueError(f"amplitude must be between 0 and {MAX_AMPLITUDE}")
    t = np.arange(round(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    fade = np.clip(np.minimum(t, seconds - t) / max(fade_seconds, 1e-9), 0, 1)
    tones = carrier_hz + np.array([-0.5, 0.5]) * beat_hz
    return amplitude * fade[:, None] * np.sin(2 * np.pi * t[:, None] * tones)


def write_wav(target: Path | BinaryIO, signal: np.ndarray) -> None:
    """Save as 16-bit stereo."""
    with wave.open(str(target) if isinstance(target, Path) else target, "wb") as file:
        file.setnchannels(2)
        file.setsampwidth(2)
        file.setframerate(SAMPLE_RATE)
        file.writeframes((np.clip(signal, -1, 1) * 32767).astype("<i2").tobytes())
