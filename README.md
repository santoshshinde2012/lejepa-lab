# LeJEPA Lab

**LeJEPA world models and SIGReg from scratch: representation collapse, anti-collapse regularizers, latent prediction under background clutter, and latent rollouts on 8x8 digits.**

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Lint: Ruff](https://img.shields.io/badge/lint-ruff-261230.svg)](https://github.com/astral-sh/ruff)
[![Typed: mypy](https://img.shields.io/badge/typed-mypy-blue.svg)](https://mypy-lang.org/)

## Overview

A Joint Embedding Predictive Architecture (JEPA) learns by predicting the embedding of one part of an input from another part. Without care, the encoder can collapse to a constant embedding, which makes the prediction loss zero but the representation useless. LeJEPA prevents collapse with SIGReg, which checks random one-dimensional projections of the embeddings against an isotropic Gaussian, and needs no EMA target network.

This repository implements convolutional encoders, latent and pixel predictors, and several anti-collapse choices (EMA target, VICReg, SIGReg), then measures collapse, sensitivity to SIGReg's trade-off weight and number of slices, robustness to background clutter, the effect of the masking ratio, and multi-step latent rollouts. Every experiment saves its measured output to `results/*.json`, so the numbers below can be inspected and reproduced.

## Key Measured Results

Measured on an Apple M5 Max (18 cores, 36 GB RAM) on the Apple GPU (MPS), Python 3.12.13 and PyTorch 2.16.0 (see `results/00_machine.json`). Probe accuracy is a linear classifier on frozen embeddings of 8x8 digits (chance 0.1).

| Experiment | What was measured | Result |
|---|---|---|
| By hand (`01_by_hand.json`) | SIGReg score of three clouds (512 points, 8 dimensions, 64 slices) | Collapsed 209.29, anisotropic 99.71, isotropic 0.93 |
| Collapse (`02_collapse_vs_sigreg.json`) | Probe accuracy | Naive JEPA 0.0831; I-JEPA (EMA target) 0.9144; JEPA + VICReg 0.9798; LeJEPA (SIGReg, no EMA) 0.9622 |
| Collapse (`02_collapse_vs_sigreg.json`) | Smallest embedding standard deviation | Naive JEPA 0.0004; EMA 0.1288; VICReg 0.4386; LeJEPA 0.6388 |
| Clutter (`03_pixel_vs_latent_distractors.json`) | Object-position readout at clutter level 0.0 -> 1.5 | Pixel reconstruction 0.9999 -> 0.1513; LeJEPA 1.0 -> 0.9795 |
| Lambda (`04_sigreg_lambda_and_slices.json`) | Probe accuracy by SIGReg weight | 0.0: 0.0831; 0.01: 0.8640; 0.05: 0.9622; 0.2: 0.9597; 0.5: 0.9572; 1.0: 0.9572 |
| Slices (`04_sigreg_lambda_and_slices.json`) | Probe accuracy by number of slices (lambda 0.05) | 4: 0.9395; 16: 0.9597; 64: 0.9622; 256: 0.9471 |
| Masking (`05_context_masking_ratio.json`) | Probe accuracy by masked share | 0.25: 0.9698; 0.5: 0.9622; 0.625: 0.9547; 0.75: 0.9647; 0.875: 0.9496 |
| Rollout (`06_latent_rollout.json`) | Position R^2 after 1 -> 8 rollout steps, clutter level 1.5 | LeJEPA latent 0.9584 -> 0.8598; pixel-space 0.8931 -> 0.5600 |

## Measured Result Snapshots

All charts below were drawn by `python -m poc figures` from the saved measurements in `results/*.json`.

### The machine behind the measurements

![CPU vs Apple GPU timing and recorded machine and library versions](figures/machine.png)

*For 60 training steps of the small LeJEPA model, the CPU takes 3.42 s and the Apple GPU 0.46 s; versions are recorded in `results/00_machine.json`.*

### Collapse and SIGReg by hand

![Collapsed, anisotropic and isotropic clouds with their SIGReg scores](figures/by_hand_sigreg.png)

*SIGReg scores the collapsed cloud at 209.29, the anisotropic cloud at 99.71 and the isotropic cloud at 0.93.*

### Collapse and stabilization on digits

![Probe accuracy, embedding std, effective rank and Epps-Pulley statistic for four JEPA variants](figures/collapse_vs_sigreg.png)

*Naive JEPA collapses (probe accuracy 0.0831, near chance 0.1); I-JEPA with an EMA target reaches 0.9144, JEPA + VICReg 0.9798 and LeJEPA 0.9622.*

### Pixel vs. latent prediction under clutter

![Object position readout against clutter level for pixel reconstruction and LeJEPA](figures/pixel_vs_latent_distractors.png)

*As clutter grows from 0 to 1.5, the pixel reconstruction readout falls from 0.9999 to 0.1513, while LeJEPA stays at 0.9795 or above.*

### SIGReg lambda and slices

![Probe accuracy, effective rank and Epps-Pulley statistic against lambda and number of slices](figures/sigreg_lambda_and_slices.png)

*With lambda 0 the model collapses (probe accuracy 0.0831); from lambda 0.05 to 1.0 probe accuracy stays between 0.9572 and 0.9622.*

### Masking ratio

![Probe accuracy, effective rank and Epps-Pulley statistic against masking ratio](figures/context_masking_ratio.png)

*Across masked shares from 25% to 87.5%, probe accuracy stays between 0.9496 and 0.9698.*

### Latent rollout

![Position readout R² over rollout steps for latent and pixel world models](figures/latent_rollout.png)

*Over 8 rollout steps at clutter 1.5, the LeJEPA latent readout goes from 0.9584 to 0.8598, while the pixel-space readout goes from 0.8931 to 0.5600.*

## Architecture and SOLID Design

| Module | Responsibility |
|---|---|
| `poc/jepa/base.py` | `Encoder`, `Predictor`, `Regularizer` and `Probe` protocols |
| `poc/jepa/models.py` | `ConvEncoder`, `LatentPredictor`, `PixelPredictor`, `PixelDecoder`, linear and ridge probes |
| `poc/jepa/regularizers.py` | `NoReg`, `VICReg`, `SIGReg` and `EMATargetEncoder` |
| `poc/jepa/trainers.py` | `DigitJepaTrainer` and `WorldModelTrainer` with their configurations |
| `poc/jepa/data.py` | Digit data, patch masks, clutter and the moving-object world |
| `poc/jepa/metrics.py` | Effective rank and embedding spread |
| `poc/experiments/` | `Experiment` base class and one class per experiment; each returns plain data |
| `poc/results.py` | `ResultReader` / `ResultWriter` protocols and the JSON `ResultStore` |
| `poc/environment.py` | Device selection (Apple GPU when available) and machine description |
| `poc/figures.py` | Draws charts from saved results only |
| `poc/__main__.py` | Command line that wires the registries, store and figures together |

How the SOLID principles show up:

- **Single responsibility.** Models, regularizers, data, metrics, training, storage and plotting are separate modules.
- **Open/closed.** A new regularizer, probe, model or experiment is a new class registered in one place.
- **Liskov substitution.** `NoReg`, `VICReg` and `SIGReg` share the `Regularizer` protocol, so the trainer can compare them directly.
- **Interface segregation.** Encoder, predictor, regularizer and probe are separate small protocols.
- **Dependency inversion.** Trainers depend on these protocols rather than on specific regularizers or probes.

## Quickstart

```bash
git clone https://github.com/santoshshinde2012/lejepa-lab.git
cd lejepa-lab
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

Requires Python 3.12 or newer. Set `LEJEPA_DEVICE=cpu` to run on the CPU instead of the Apple GPU.

```bash
python examples/by_hand.py         # collapse and SIGReg scores of three clouds, by hand
python examples/first_model.py     # train a naive JEPA and a LeJEPA on 8x8 digits

python -m poc list                 # list the six experiments
python -m poc run by_hand          # run one experiment and save its results
python -m poc run                  # run every experiment
python -m poc figures              # redraw charts from saved results into figures/
python -m poc all                  # run every experiment and redraw every chart
```

`python -m poc run` and `python -m poc figures` accept `--figures DIR` to write charts to another folder.

## Experiments

| Name | Question |
|---|---|
| `by_hand` | How does collapse make the prediction loss zero, and how does SIGReg score three clouds? |
| `collapse_vs_sigreg` | Does naive JEPA collapse on real 8x8 digits, and which anti-collapse choice prevents it? |
| `pixel_vs_latent_distractors` | Why predict in latent space? Pixel reconstruction vs. LeJEPA as background clutter grows. |
| `sigreg_lambda_and_slices` | How sensitive is LeJEPA to its single trade-off lambda and to the number of slices? |
| `context_masking_ratio` | How does the share of masked patches change the representation learned by LeJEPA? |
| `latent_rollout` | Can a latent world model roll actions forward better than a pixel-space world model? |

## Project Structure

```
lejepa-lab/
├── examples/
│   ├── by_hand.py
│   └── first_model.py
├── poc/
│   ├── jepa/             # base, models, regularizers, trainers, data, metrics
│   ├── experiments/      # one class per experiment
│   ├── environment.py
│   ├── figures.py
│   ├── results.py
│   └── __main__.py       # python -m poc
├── figures/              # measured result charts (PNG)
├── results/              # measured outputs (JSON)
├── tests/
├── pyproject.toml
├── LICENSE
└── README.md
```

## Quality and Testing

```bash
ruff check .     # lint
mypy             # type check poc/, examples/ and tests/ (targets set in pyproject.toml)
pytest           # unit and integration tests
```

## License

Released under the [MIT License](LICENSE). Copyright (c) 2026 Santosh Shinde.
