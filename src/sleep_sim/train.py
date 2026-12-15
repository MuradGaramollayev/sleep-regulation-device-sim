"""Cross-validated sleep staging: python -m sleep_sim.train"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold

from .data import RECORDINGS, STAGES, load_night
from .staging import add_past, build_classifier, epoch_features

ROOT = Path(__file__).resolve().parents[2]


def cross_validate(nights: list[tuple[np.ndarray, np.ndarray]], folds: int = 6) -> np.ndarray:
    """Predict every night with a model that never saw this subject."""
    x = np.concatenate([features for features, _ in nights])
    y = np.concatenate([stages for _, stages in nights])
    group = np.repeat(np.arange(len(nights)), [len(stages) for _, stages in nights])
    predicted = np.empty_like(y)
    for train, test in GroupKFold(folds).split(x, y, group):
        predicted[test] = build_classifier().fit(x[train], y[train]).predict(x[test])
    return predicted


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data", help="dataset folder")
    args = parser.parse_args()
    nights, subjects = [], []
    for recording in RECORDINGS:
        night = load_night(recording, args.data)
        nights.append((add_past(epoch_features(night.epochs, night.rate)), night.stages))
        subjects.append(night.subject)
        print(f"{night.subject}: {len(night.stages)} epochs")
    y = np.concatenate([stages for _, stages in nights])
    predicted = cross_validate(nights)
    parts = np.split(np.arange(len(y)), np.cumsum([len(s) for _, s in nights])[:-1])
    kappas = [float(cohen_kappa_score(y[p], predicted[p])) for p in parts]
    f1 = f1_score(y, predicted, average=None)
    results = {
        "subjects": len(nights),
        "epochs": len(y),
        "accuracy": float(accuracy_score(y, predicted)),
        "kappa": float(cohen_kappa_score(y, predicted)),
        "macro_f1": float(f1.mean()),
        "f1": dict(zip(STAGES, map(float, f1), strict=True)),
        "epochs_per_stage": dict(zip(STAGES, np.bincount(y).tolist(), strict=True)),
        "kappa_per_subject": dict(zip(subjects, kappas, strict=True)),
    }
    print(json.dumps(results, indent=2))
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/results.json").write_text(json.dumps(results, indent=2) + "\n", newline="\n")
    # One night for the dashboard: stages only, no recordings
    example = parts[0]
    rows = ["epoch,scored,predicted"] + [
        f"{i},{y[k]},{predicted[k]}" for i, k in enumerate(example)
    ]
    (ROOT / "results/example_night.csv").write_text("\n".join(rows) + "\n", newline="\n")
    plot(y, predicted, example, ROOT / "docs/figures")


def plot(y: np.ndarray, predicted: np.ndarray, example: np.ndarray, folder: Path) -> None:
    """Confusion matrix and one hypnogram."""
    plt.rcParams.update({"figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False})
    matrix = confusion_matrix(y, predicted, normalize="true")
    figure, axis = plt.subplots(figsize=(4.8, 4.2))
    axis.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
    for i in range(5):
        for j in range(5):
            colour = "white" if matrix[i, j] > 0.5 else "black"
            axis.text(j, i, f"{100 * matrix[i, j]:.0f}", ha="center", va="center", color=colour)
    axis.set_xticks(range(5), STAGES)
    axis.set_yticks(range(5), STAGES)
    axis.set(xlabel="Predicted", ylabel="Scored by expert", title="Share of each stage (%)")
    figure.tight_layout()
    figure.savefig(folder / "confusion.png")

    order = np.array([0, 2, 3, 4, 1])  # Wake, REM, N1, N2, N3 from top to bottom
    hours = np.arange(len(example)) / 120
    figure, axes = plt.subplots(2, 1, figsize=(8, 4), sharex=True)
    for axis, values, title, colour in (
        (axes[0], y[example], "Scored by expert", "#475569"),
        (axes[1], predicted[example], "Predicted", "#1d4ed8"),
    ):
        axis.step(hours, order[values], where="post", color=colour, lw=1.2)
        axis.set_yticks(range(5), ["Wake", "REM", "N1", "N2", "N3"])
        axis.invert_yaxis()
        axis.set_title(title, fontsize=10, loc="left")
    axes[1].set_xlabel("Time (h)")
    figure.tight_layout()
    figure.savefig(folder / "hypnogram.png")


if __name__ == "__main__":
    main()
