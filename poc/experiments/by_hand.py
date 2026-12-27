"""How does collapse make the prediction loss zero, and how does SIGReg score three clouds?"""

from typing import Any, ClassVar

import torch

from ..jepa.regularizers import epps_pulley, sigreg_statistic
from .base import Experiment
from .common import r4

N_CLOUD = 512
DIM = 8
SEED = 7


def collapse_example() -> dict[str, Any]:
    """Three target embeddings and a predictor that outputs their mean, then the collapsed case."""
    targets = torch.tensor([[1.0, 2.0], [3.0, 0.0], [2.0, 1.0]], dtype=torch.float64)
    mean = targets.mean(0)
    mse_mean = float(((targets - mean) ** 2).mean())
    constant = torch.tensor([2.0, 1.0], dtype=torch.float64)
    collapsed = constant.repeat(3, 1)
    mse_collapsed = float(((collapsed - constant) ** 2).mean())
    rows = []
    for i in range(3):
        rows.append(
            {
                "target": [r4(v) for v in targets[i]],
                "squared_error_to_mean": r4(float(((targets[i] - mean) ** 2).mean())),
                "collapsed_target": [r4(v) for v in collapsed[i]],
            }
        )
    return {
        "rows": rows,
        "mean_target": [r4(v) for v in mean],
        "mse_predict_mean": r4(mse_mean),
        "constant": [r4(v) for v in constant],
        "mse_collapsed": r4(mse_collapsed),
    }


def clouds() -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(SEED)
    iso = torch.randn(N_CLOUD, DIM, generator=g)
    collapsed = torch.zeros(N_CLOUD, DIM) + 0.01 * torch.randn(N_CLOUD, DIM, generator=g)
    stretched = torch.randn(N_CLOUD, DIM, generator=g)
    stretched[:, 0] *= 4.0
    stretched[:, 1:] *= 0.25
    return {"collapsed": collapsed, "anisotropic": stretched, "isotropic": iso}


def by_hand() -> dict[str, Any]:
    g = torch.Generator().manual_seed(SEED + 1)
    g = torch.Generator().manual_seed(SEED + 1)
    dirs = torch.randn(DIM, 64, generator=g)
    dirs = dirs / dirs.norm(dim=0, keepdim=True)
    out: dict[str, Any] = {"collapse": collapse_example(), "clouds": []}
    t = torch.linspace(-5, 5, 17)
    for name, z in clouds().items():
        proj = z @ dirs
        stats = epps_pulley(proj)
        # one fixed direction for the worked characteristic-function table: first coordinate axis
        axis = z[:, 0]
        table = []
        for tv in (0.5, 1.0, 2.0, 3.0):
            re = float(torch.cos(tv * axis).mean())
            im = float(torch.sin(tv * axis).mean())
            tgt = float(torch.exp(torch.tensor(-0.5 * tv * tv)))
            table.append(
                {
                    "t": tv,
                    "ecf_real": r4(re),
                    "ecf_imag": r4(im),
                    "gaussian_cf": r4(tgt),
                    "squared_gap": r4((re - tgt) ** 2 + im**2),
                }
            )
        std = z.std(0)
        out["clouds"].append(
            {
                "cloud": name,
                "sigreg": r4(float(sigreg_statistic(z, directions=dirs))),
                "ep_slice_min": r4(float(stats.min())),
                "ep_slice_max": r4(float(stats.max())),
                "std_min": r4(float(std.min())),
                "std_mean": r4(float(std.mean())),
                "std_max": r4(float(std.max())),
                "projection_std_first_axis": r4(float(axis.std())),
                "cf_table": table,
                "points_2d": [[r4(a), r4(b)] for a, b in z[:300, :2]],
                "projection_first_axis": [r4(v) for v in axis],
            }
        )
    out["n"] = N_CLOUD
    out["dim"] = DIM
    out["slices"] = 64
    out["t_grid"] = [r4(v) for v in t]
    return out


class ByHand(Experiment):
    name: ClassVar[str] = "01_by_hand"

    def run(self) -> Any:
        return by_hand()
