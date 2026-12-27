"""Contracts for encoders, predictors, regularizers and probes."""

from typing import Protocol

import numpy as np
import torch
from torch import nn


class Encoder(Protocol):
    """Maps an image (and an optional mask) to an embedding."""

    def __call__(self, img: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor: ...


class Predictor(Protocol):
    """Predicts a target embedding from a context embedding and a condition."""

    def __call__(self, z_ctx: torch.Tensor, cond: torch.Tensor) -> torch.Tensor: ...


class Regularizer(Protocol):
    """A penalty on a batch of embeddings that discourages collapse."""

    name: str

    def __call__(self, z: torch.Tensor) -> torch.Tensor: ...

    def module(self) -> nn.Module | None: ...


class Probe(Protocol):
    """A frozen linear readout fitted on top of embeddings."""

    def fit(self, z: np.ndarray, y: np.ndarray) -> "Probe": ...

    def predict(self, z: np.ndarray) -> np.ndarray: ...

    def score(self, z: np.ndarray, y: np.ndarray) -> float: ...
