"""Shared evaluation helpers."""

from functools import cache
from typing import Any

import numpy as np
import torch

from ..environment import device
from ..jepa.data import DigitData, render_world, sample_positions
from ..jepa.metrics import effective_rank, embedding_std, gaussianity
from ..jepa.models import ConvEncoder, LinearClassifierProbe, RidgeProbe
from ..jepa.trainers import DigitJepaTrainer, JepaConfig, WorldConfig, WorldModel, WorldModelTrainer


def r4(x: float) -> float:
    return round(float(x), 4)


@torch.no_grad()
def embed_digits(enc: ConvEncoder, x: torch.Tensor) -> np.ndarray:
    z: np.ndarray = enc(x.to(device())).cpu().numpy()
    return z


def digit_report(enc: ConvEncoder, data: DigitData) -> dict[str, Any]:
    """Frozen linear probe accuracy on held-out digits, plus representation statistics."""
    ztr = embed_digits(enc, data.x_train)
    zte = embed_digits(enc, data.x_test)
    probe = LinearClassifierProbe().fit(ztr, data.y_train)
    z = torch.tensor(zte)
    std = embedding_std(z)
    return {
        "probe_accuracy": r4(probe.score(zte, data.y_test)),
        "effective_rank": r4(effective_rank(z)),
        "std_min": r4(std["std_min"]),
        "std_mean": r4(std["std_mean"]),
        "std_max": r4(std["std_max"]),
        "epps_pulley": r4(gaussianity(z)),
    }


@torch.no_grad()
def embed_world(enc: ConvEncoder, x: torch.Tensor) -> np.ndarray:
    z: np.ndarray = enc(x.to(device())).cpu().numpy()
    return z


def world_probe_data(level: float, seed: int = 99) -> tuple[torch.Tensor, ...]:
    g = torch.Generator().manual_seed(seed)
    ptr = sample_positions(2000, g)
    pte = sample_positions(1000, g)
    return render_world(ptr, g, level), ptr.float(), render_world(pte, g, level), pte.float()


def fit_position_probe(enc: ConvEncoder, level: float) -> tuple[RidgeProbe, float]:
    xtr, ptr, xte, pte = world_probe_data(level)
    probe = RidgeProbe().fit(embed_world(enc, xtr), ptr.numpy())
    return probe, r4(probe.score(embed_world(enc, xte), pte.numpy()))


def position_r2(enc: ConvEncoder, level: float) -> float:
    return fit_position_probe(enc, level)[1]


@cache
def trained_digits(
    kind: str, steps: int, lam: float = 0.05, n_slices: int = 64, mask_ratio: float = 0.5
) -> Any:
    """Train one digit model once; identical settings in different experiments share it."""
    cfg = JepaConfig(steps=steps, lam=lam, n_slices=n_slices, mask_ratio=mask_ratio)
    return DigitJepaTrainer(DigitData(), device(), cfg).fit(kind)


@cache
def trained_world(kind: str, level: float) -> WorldModel:
    """Train one world model once; identical settings in different experiments share it."""
    return WorldModelTrainer(level, device(), WorldConfig()).fit(kind)
