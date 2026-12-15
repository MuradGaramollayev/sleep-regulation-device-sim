"""Download and preprocessing of Sleep-EDF Expanded (PhysioNet)."""

import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

BASE = "https://physionet-open.s3.amazonaws.com/sleep-edfx/1.0.0/sleep-cassette/"
CHANNELS = ["EEG Fpz-Cz", "EEG Pz-Oz", "EOG horizontal"]
STAGES = ["Wake", "N1", "N2", "N3", "REM"]
LABELS = {
    "Sleep stage W": 0,
    "Sleep stage 1": 1,
    "Sleep stage 2": 2,
    "Sleep stage 3": 3,
    "Sleep stage 4": 3,  # merged with stage 3, as in the AASM scoring rules
    "Sleep stage R": 4,
}
EPOCH_SECONDS = 30

# First night of the first twelve subjects. The last letter names the scorer.
RECORDINGS = [
    ("SC4001E0", "SC4001EC"),
    ("SC4011E0", "SC4011EH"),
    ("SC4021E0", "SC4021EH"),
    ("SC4031E0", "SC4031EC"),
    ("SC4041E0", "SC4041EC"),
    ("SC4051E0", "SC4051EC"),
    ("SC4061E0", "SC4061EC"),
    ("SC4071E0", "SC4071EC"),
    ("SC4081E0", "SC4081EC"),
    ("SC4091E0", "SC4091EC"),
    ("SC4101E0", "SC4101EC"),
    ("SC4111E0", "SC4111EC"),
]


@dataclass(frozen=True)
class Night:
    """One recording: epochs have the shape (epoch, channel, sample)."""

    subject: str
    epochs: np.ndarray
    stages: np.ndarray
    rate: float


def fetch(name: str, folder: Path) -> Path:
    """Download one file unless it is already there."""
    if not re.fullmatch(r"SC4\d{3}E[A-Z0-9]-(PSG|Hypnogram)\.edf", name):
        raise ValueError(f"unexpected file name: {name}")
    target = folder / name
    if not target.exists():
        folder.mkdir(parents=True, exist_ok=True)
        partial = target.with_suffix(".part")
        urllib.request.urlretrieve(BASE + name, partial)
        partial.rename(target)
    return target


def load_night(recording: tuple[str, str], folder: Path, margin_minutes: int = 30) -> Night:
    """Cut a recording into scored 30-second epochs.

    The recordings cover about 20 hours. Only sleep and 30 minutes of wake on
    each side are kept, which is the usual choice for this dataset.
    """
    import mne

    raw = mne.io.read_raw_edf(
        fetch(f"{recording[0]}-PSG.edf", folder), include=CHANNELS, preload=True, verbose="ERROR"
    )
    raw.filter(0.3, 35, verbose="ERROR")
    notes = mne.read_annotations(fetch(f"{recording[1]}-Hypnogram.edf", folder))
    rate = raw.info["sfreq"]
    size = int(EPOCH_SECONDS * rate)
    signal = raw.get_data(picks=CHANNELS) * 1e6  # microvolt
    total = signal.shape[1] // size
    stages = np.full(total, -1)
    for note in notes:
        first = round(note["onset"] / EPOCH_SECONDS)
        last = first + round(note["duration"] / EPOCH_SECONDS)
        stages[first:last] = LABELS.get(str(note["description"]), -1)
    asleep = np.flatnonzero(stages > 0)
    margin = margin_minutes * 60 // EPOCH_SECONDS
    window = slice(max(asleep[0] - margin, 0), asleep[-1] + margin + 1)
    epochs = signal[:, : total * size].reshape(len(CHANNELS), total, size).transpose(1, 0, 2)
    epochs, stages = epochs[window], stages[window]
    scored = stages >= 0
    return Night(recording[0][:5], epochs[scored], stages[scored], rate)
