# sleep-regulation-device-sim

Software simulation of a device that follows the sleep stage and chooses a matching sound, with a biometric fail-safe.

[![CI](https://github.com/MuradGaramollayev/sleep-regulation-device-sim/actions/workflows/ci.yml/badge.svg)](https://github.com/MuradGaramollayev/sleep-regulation-device-sim/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

> **Software simulation of the concept in the paper. No hardware or human trials.**
>
> Reimplementation (2026) of the software idea behind my 2025 project. The original code was lost.

The concept comes from M. Garamollayev, J. Ashurlu, S. Aliyeva, *"Development of a Device for Regulating Sleep and Circadian Rhythm in Microgravity"*, 76th International Astronautical Congress, Sydney, 2025, IAC-25-A1,IP,59,x98506, [doi:10.52202/083074-0079](https://doi.org/10.52202/083074-0079).

This is not a medical device. The project makes no claim that binaural beats improve sleep.

## How it works

```mermaid
flowchart LR
    E[EEG and EOG<br/>30-second epochs] --> F[Band-power features]
    F --> C[Stage classifier]
    C --> T[Target beat<br/>frequency]
    B[Heart rate, SpO2<br/>simulated] --> S{Fail-safe}
    T --> S
    S -->|run| A[Binaural tone]
    S -->|hold or stop| Q[Silence]
```

| Part | Data | File |
|---|---|---|
| Sleep staging | Real recordings from Sleep-EDF | `staging.py`, `train.py` |
| Sound generator | Computed | `audio.py` |
| Fail-safe | Simulated heart rate and oxygen | `safety.py` |
| Control loop and faults | Replay of one night | `device.py` |
| Dashboard | Replay of one night | `dashboard.py` |

## Results

Sleep staging on the first night of 12 subjects (11,945 epochs), six-fold cross-validation. The subject being tested is never part of the training data. From `python -m sleep_sim.train` ([results/results.json](results/results.json)):

| Measure | Value |
|---|---|
| Accuracy | 84.6 % |
| Cohen's kappa | 0.785 (0.71 to 0.87 per subject) |
| Macro F1 | 0.794 |

| Stage | Wake | N1 | N2 | N3 | REM |
|---|---|---|---|---|---|
| F1 | 0.90 | 0.50 | 0.89 | 0.86 | 0.81 |
| Epochs | 2041 | 842 | 5485 | 1618 | 1959 |

N1 is the weak point. It is short, rare and similar to wake and REM.

![Confusion matrix](docs/figures/confusion.png)
![Scored and predicted night](docs/figures/hypnogram.png)

### Fail-safe

The first bad reading silences the device. A confirmed problem (three epochs out of range or four without a signal) locks it until a person resets it. A single implausible jump only causes a pause. These cases are covered by tests.

## Quick start

```bash
pip install -e ".[dev]"
streamlit run dashboard.py     # works at once with the included example night
pytest                         # no download needed
python -m sleep_sim.train      # downloads about 600 MB from PhysioNet on the first run
```

![Dashboard](docs/figures/dashboard.png)

## Data

B. Kemp, A. H. Zwinderman, B. Tuk, H. A. C. Kamphuisen, J. J. L. Oberyé, "Analysis of a sleep-dependent neuronal feedback loop: the slow-wave microcontinuity of the EEG", *IEEE Transactions on Biomedical Engineering* 47(9), 2000. [Sleep-EDF Expanded](https://physionet.org/content/sleep-edfx/1.0.0/), PhysioNet, Open Data Commons Attribution License v1.0. PhysioNet: A. L. Goldberger et al., *Circulation* 101(23), 2000.

Recordings are not stored here. `results/example_night.csv` contains only the stage labels of one night.

## Limitations

- The volunteers slept on Earth. Nothing is known here about sleep in microgravity.
- Twelve subjects are a small sample.
- The band-pass filter works on the whole recording. A live device would need a causal filter.
- The simulation has no feedback: the sound does not change the recorded sleep.
- The mapping from stage to beat frequency follows the concept and is not backed by a trial.
- The fail-safe limits are example values, not medical limits.

## Project status and history

Written in December 2026. The project won first place at the STARTECH project competition at GUHEM in Bursa; this repository is a new software simulation and not the version shown there. An AI coding assistant was used, as the commit trailers show.

## License

[MIT](LICENSE) for the code. The dataset has its own licence.
