"""Can a latent world model roll actions forward better than a pixel-space world model?"""

from typing import Any, ClassVar

import torch

from ..jepa.data import (
    action_condition,
    apply_action,
    render_world,
    sample_actions,
    sample_positions,
)
from ..jepa.trainers import WorldConfig
from .base import Experiment
from .common import device, embed_world, fit_position_probe, r4, trained_world

LEVEL = 1.5
HORIZONS = (1, 2, 4, 6, 8)
MAX_H = 8
N_ROLLOUT = 500


def rollout(model: Any, level: float) -> dict[int, float]:
    probe, _ = fit_position_probe(model.encoder, level)
    g = torch.Generator().manual_seed(7)
    pos = sample_positions(N_ROLLOUT, g)
    x = render_world(pos, g, level).to(device())
    with torch.no_grad():
        z = model.encoder(x)
    pix = x
    out: dict[int, float] = {}
    for h in range(1, MAX_H + 1):
        act = sample_actions(N_ROLLOUT, g)
        pos = apply_action(pos, act)
        a = action_condition(act).to(device())
        with torch.no_grad():
            if model.kind == "lejepa":
                z = model.head(z, a)
                pred = z.cpu().numpy()
            else:
                pix = model.head(model.encoder(pix), a).view(N_ROLLOUT, 8, 8)
                pred = embed_world(model.encoder, pix)
        out[h] = r4(probe.score(pred, pos.numpy()))
    return out


class LatentRollout(Experiment):
    name: ClassVar[str] = "06_latent_rollout"

    def run(self) -> Any:
        models = []
        for kind, label in (
            ("lejepa", "LeJEPA latent world model"),
            ("pixel", "Pixel-space world model"),
        ):
            model = trained_world(kind, LEVEL)
            _, base = fit_position_probe(model.encoder, LEVEL)
            curve = rollout(model, level=LEVEL)
            models.append(
                {
                    "kind": kind,
                    "model": label,
                    "probe_r2_on_real_frames": base,
                    "rows": [{"horizon": h, "position_r2": curve[h]} for h in range(1, MAX_H + 1)],
                }
            )
        return {
            "level": LEVEL,
            "horizons": list(HORIZONS),
            "n_rollout": N_ROLLOUT,
            "steps": WorldConfig().steps,
            "models": models,
        }
