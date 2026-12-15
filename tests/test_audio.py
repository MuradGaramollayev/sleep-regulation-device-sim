import wave

import numpy as np
import pytest

from sleep_sim.audio import SAMPLE_RATE, binaural, write_wav


def dominant(signal):
    spectrum = np.abs(np.fft.rfft(signal))
    return np.fft.rfftfreq(len(signal), 1 / SAMPLE_RATE)[spectrum.argmax()]


def test_ears_differ_by_the_beat_frequency():
    signal = binaural(6.0, seconds=10, fade_seconds=0)
    left, right = dominant(signal[:, 0]), dominant(signal[:, 1])
    assert (left, right) == pytest.approx((197, 203), abs=0.1)


def test_signal_fades_and_stays_quiet():
    signal = binaural(4.0, seconds=2, amplitude=0.1)
    assert abs(signal).max() <= 0.1
    assert abs(signal[:10]).max() < 1e-3
    assert abs(signal[-10:]).max() < 1e-3


@pytest.mark.parametrize(
    "options", [{"beat_hz": 0}, {"beat_hz": 50}, {"beat_hz": 5, "amplitude": 1}]
)
def test_unsafe_settings_are_refused(options):
    with pytest.raises(ValueError, match="must be between"):
        binaural(seconds=1, **options)


def test_wav_file(tmp_path):
    path = tmp_path / "tone.wav"
    write_wav(path, binaural(4.0, seconds=1))
    with wave.open(str(path)) as file:
        assert file.getnchannels() == 2
        assert file.getnframes() == SAMPLE_RATE
