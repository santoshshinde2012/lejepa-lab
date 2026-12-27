"""Representation metrics: effective rank, embedding spread, Gaussianity, probes."""

import torch

from .regularizers import random_slices, sigreg_statistic


def effective_rank(z: torch.Tensor) -> float:
    """exp(entropy of the normalized singular values) of the centered embeddings."""
    zc = z - z.mean(0)
    s = torch.linalg.svdvals(zc.double().cpu())
    p = s / s.sum()
    p = p[p > 0]
    return float(torch.exp(-(p * torch.log(p)).sum()))


def embedding_std(z: torch.Tensor) -> dict[str, float]:
    std = z.std(0)
    return {
        "std_min": float(std.min()),
        "std_mean": float(std.mean()),
        "std_max": float(std.max()),
    }


def gaussianity(z: torch.Tensor, n_slices: int = 256, seed: int = 0) -> float:
    """Mean Epps-Pulley statistic over fixed random projections (lower = closer to N(0, I))."""
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(z.shape[1], n_slices, generator=g)
    a = (a / a.norm(dim=0, keepdim=True)).to(z.device)
    return float(sigreg_statistic(z, directions=a))


def slice_statistics(z: torch.Tensor, n_slices: int = 64, seed: int = 0) -> list[float]:
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(z.shape[1], n_slices, generator=g)
    a = a / a.norm(dim=0, keepdim=True)
    return [round(float(v), 4) for v in (z.cpu() @ a).std(0)]


__all__ = [
    "effective_rank",
    "embedding_std",
    "gaussianity",
    "random_slices",
    "slice_statistics",
]
