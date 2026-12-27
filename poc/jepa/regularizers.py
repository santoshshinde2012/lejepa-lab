"""Anti-collapse regularizers: none, VICReg, SIGReg, and the EMA target encoder."""

import copy

import torch
from torch import nn

EP_T_MAX = 5.0
EP_KNOTS = 17


def random_slices(dim: int, n_slices: int, device: torch.device | str = "cpu") -> torch.Tensor:
    """n_slices unit vectors drawn uniformly from the sphere S^{dim-1}."""
    a = torch.randn(dim, n_slices, device=device)
    return a / a.norm(dim=0, keepdim=True)


def epps_pulley(x: torch.Tensor, t: torch.Tensor | None = None) -> torch.Tensor:
    """Epps-Pulley statistic per column of x (N, M): N * integral |ecf(t) - exp(-t^2/2)|^2 w(t) dt.

    w(t) = exp(-t^2/2), integrated on [-5, 5] with the trapezoidal rule on 17 knots,
    as in Algorithm 1 of Balestriero and LeCun (2025).
    """
    n = x.shape[0]
    if t is None:
        t = torch.linspace(-EP_T_MAX, EP_T_MAX, EP_KNOTS, device=x.device)
    xt = x.unsqueeze(-1) * t
    re = torch.cos(xt).mean(0)
    im = torch.sin(xt).mean(0)
    target = torch.exp(-0.5 * t**2)
    err = ((re - target) ** 2 + im**2) * target
    return torch.trapezoid(err, t, dim=-1) * n


def sigreg_statistic(
    z: torch.Tensor, n_slices: int = 64, directions: torch.Tensor | None = None
) -> torch.Tensor:
    """SIGReg: mean Epps-Pulley statistic of the 1D projections z @ a over random slices."""
    a = directions if directions is not None else random_slices(z.shape[1], n_slices, z.device)
    return epps_pulley(z @ a).mean()


class NoReg(nn.Module):
    """No regularizer: pure latent prediction, which can collapse to a constant."""

    name = "none"

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return z.new_zeros(())

    def module(self) -> nn.Module | None:
        return None


class VICReg(nn.Module):
    """Variance hinge (std at least gamma) plus squared off-diagonal covariance."""

    name = "vicreg"

    def __init__(self, gamma: float = 1.0, cov_weight: float = 1.0) -> None:
        super().__init__()
        self.gamma = gamma
        self.cov_weight = cov_weight

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        n, k = z.shape
        std = torch.sqrt(z.var(0) + 1e-4)
        var_loss = torch.relu(self.gamma - std).mean()
        zc = z - z.mean(0)
        cov = zc.T @ zc / (n - 1)
        off = cov - torch.diag(torch.diagonal(cov))
        return var_loss + self.cov_weight * off.square().sum() / k

    def module(self) -> nn.Module | None:
        return self


class SIGReg(nn.Module):
    """Sketched Isotropic Gaussian Regularization with the Epps-Pulley test."""

    name = "sigreg"

    def __init__(self, n_slices: int = 64) -> None:
        super().__init__()
        self.n_slices = n_slices

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return sigreg_statistic(z, self.n_slices)

    def module(self) -> nn.Module | None:
        return self


class EMATargetEncoder:
    """I-JEPA style target encoder: stop-gradient copy updated by momentum averaging."""

    name = "ema"

    def __init__(self, online: nn.Module, momentum: float = 0.996) -> None:
        self.target = copy.deepcopy(online)
        for p in self.target.parameters():
            p.requires_grad_(False)
        self.momentum = momentum

    @torch.no_grad()
    def update(self, online: nn.Module) -> None:
        m = self.momentum
        for pt, po in zip(self.target.parameters(), online.parameters(), strict=True):
            pt.mul_(m).add_(po.detach(), alpha=1 - m)

    def __call__(self, img: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        with torch.no_grad():
            out: torch.Tensor = self.target(img, mask)
        return out
