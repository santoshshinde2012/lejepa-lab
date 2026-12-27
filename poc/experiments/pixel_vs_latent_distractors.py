"""Why predict in latent space? Pixel reconstruction vs LeJEPA as background clutter grows."""

from typing import Any, ClassVar

from ..jepa.data import GRID, render_world, sample_positions
from ..jepa.trainers import WorldConfig
from .base import Experiment
from .common import position_r2, trained_world

LEVELS = (0.0, 0.25, 0.5, 1.0, 1.5)
KINDS = (("ae", "Pixel reconstruction (autoencoder)"), ("lejepa", "LeJEPA (latent prediction)"))


def example_frames(level: float, n: int = 4) -> list[list[float]]:
    import torch

    g = torch.Generator().manual_seed(3)
    pos = sample_positions(n, g)
    x = render_world(pos, g, level)
    return [[round(float(v), 3) for v in img.flatten()] for img in x]


class PixelVsLatentDistractors(Experiment):
    name: ClassVar[str] = "03_pixel_vs_latent_distractors"

    def run(self) -> Any:
        rows = []
        for level in LEVELS:
            row: dict[str, Any] = {"level": level}
            for kind, _ in KINDS:
                model = trained_world(kind, level)
                row[kind] = position_r2(model.encoder, level)
            row["frames"] = example_frames(level)
            rows.append(row)
        cfg = WorldConfig()
        return {
            "levels": list(LEVELS),
            "steps": cfg.steps,
            "lam": cfg.lam,
            "dim": cfg.dim,
            "bottleneck": cfg.bottleneck,
            "grid": GRID,
            "models": [{"kind": k, "model": m} for k, m in KINDS],
            "rows": rows,
        }
