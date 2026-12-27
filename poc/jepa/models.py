"""Encoders, latent predictors, pixel decoders and frozen linear probes."""

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression, Ridge
from torch import nn


class ConvEncoder(nn.Module):
    """Small conv encoder for 8x8 images. With masks, the mask is a second input channel."""

    def __init__(self, dim: int = 32, in_channels: int = 1, use_mask: bool = False) -> None:
        super().__init__()
        self.use_mask = use_mask
        cin = in_channels + (1 if use_mask else 0)
        self.net = nn.Sequential(
            nn.Conv2d(cin, 32, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.GELU(),
            nn.Flatten(),
            nn.Linear(64 * 64, 128),
            nn.GELU(),
            nn.Linear(128, dim),
        )

    def forward(self, img: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        if img.dim() == 3:
            img = img[:, None]
        if self.use_mask:
            if mask is None:
                mask = torch.zeros_like(img[:, 0])
            if mask.dim() == 3:
                mask = mask[:, None]
            img = torch.cat([img * (1 - mask), mask], 1)
        out: torch.Tensor = self.net(img)
        return out


class LatentPredictor(nn.Module):
    """g_phi(z_ctx, cond): predicts the target embedding from the context embedding."""

    def __init__(self, dim: int = 32, cond_dim: int = 16, hidden: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim + cond_dim, hidden), nn.GELU(), nn.Linear(hidden, dim)
        )

    def forward(self, z_ctx: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.net(torch.cat([z_ctx, cond], -1))
        return out


class PixelPredictor(nn.Module):
    """Pixel-space world model d(x_t, a_t) -> x_{t+1}, built on the same encoder."""

    def __init__(
        self, dim: int = 32, cond_dim: int = 4, out_dim: int = 64, hidden: int = 128
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim + cond_dim, hidden), nn.GELU(), nn.Linear(hidden, out_dim)
        )

    def forward(self, z_ctx: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.net(torch.cat([z_ctx, cond], -1))
        return out


class PixelDecoder(nn.Module):
    """Autoencoder decoder with a narrow bottleneck, so latent capacity is limited."""

    def __init__(
        self, dim: int = 32, bottleneck: int = 8, out_dim: int = 64, hidden: int = 128
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, bottleneck),
            nn.GELU(),
            nn.Linear(bottleneck, hidden),
            nn.GELU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.net(z)
        return out


class LinearClassifierProbe:
    """Frozen linear probe for classification (logistic regression)."""

    def __init__(self) -> None:
        self.model = LogisticRegression(max_iter=2000)

    def fit(self, z: np.ndarray, y: np.ndarray) -> "LinearClassifierProbe":
        self.model.fit(z, y)
        return self

    def predict(self, z: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.predict(z))

    def score(self, z: np.ndarray, y: np.ndarray) -> float:
        return float(np.mean(self.predict(z) == y))


class RidgeProbe:
    """Frozen linear probe for regression (ridge regression)."""

    def __init__(self, alpha: float = 1.0) -> None:
        self.model = Ridge(alpha=alpha)

    def fit(self, z: np.ndarray, y: np.ndarray) -> "RidgeProbe":
        self.model.fit(z, y)
        return self

    def predict(self, z: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.predict(z))

    def score(self, z: np.ndarray, y: np.ndarray) -> float:
        from sklearn.metrics import r2_score

        return float(r2_score(y, self.predict(z)))
