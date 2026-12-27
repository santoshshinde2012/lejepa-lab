"""Dataset A: real 8x8 digits. Dataset B: a moving object on flickering clutter."""

from dataclasses import dataclass

import numpy as np
import torch
from sklearn.datasets import load_digits

GRID = 8
PATCH = 2
N_PATCHES = (GRID // PATCH) ** 2  # 16


def patch_masks(n: int, ratio: float, gen: torch.Generator) -> torch.Tensor:
    """Mask a share of the 16 patches of 2x2 pixels. Returns (n, 8, 8) with 1 on masked pixels."""
    k = round(ratio * N_PATCHES)
    order = torch.rand(n, N_PATCHES, generator=gen).argsort(dim=1)
    m = torch.zeros(n, N_PATCHES)
    m.scatter_(1, order[:, :k], 1.0)
    side = GRID // PATCH
    return m.view(n, side, side).repeat_interleave(PATCH, 1).repeat_interleave(PATCH, 2)


def patch_condition(mask: torch.Tensor) -> torch.Tensor:
    """The 16 patch-level mask flags, used as the predictor condition."""
    return torch.nn.functional.avg_pool2d(mask[:, None], PATCH).flatten(1)


@dataclass
class DigitData:
    """Real 8x8 handwritten digits scaled to [0, 1], split into train and held-out test."""

    n_train: int = 1400
    seed: int = 0

    def __post_init__(self) -> None:
        d = load_digits()
        x = torch.tensor(d.images / 16.0, dtype=torch.float32)
        y = np.asarray(d.target)
        idx = np.random.default_rng(self.seed).permutation(len(x))
        tr, te = idx[: self.n_train], idx[self.n_train :]
        self.x_train, self.y_train = x[tr], y[tr]
        self.x_test, self.y_test = x[te], y[te]

    def __len__(self) -> int:
        return len(self.x_train) + len(self.x_test)


# A 4x4 rounded shape. Its top-left corner sits at (row, col) with row, col in 0..4.
SHAPE = torch.tensor(
    [
        [0.0, 1, 1, 0],
        [1, 1, 1, 1],
        [1, 1, 1, 1],
        [0, 1, 1, 0],
    ]
)
MAX_POS = GRID - 4  # 4
ACTIONS = torch.tensor([[-1, 0], [1, 0], [0, -1], [0, 1]])  # up, down, left, right
N_ACTIONS = 4


def clutter(n: int, gen: torch.Generator, level: float) -> torch.Tensor:
    """Structured background clutter: random 2x2 tiles, resampled independently every frame."""
    tiles = torch.randn(n, GRID // 2, GRID // 2, generator=gen) * level
    return tiles.repeat_interleave(2, 1).repeat_interleave(2, 2)


def render_world(pos: torch.Tensor, gen: torch.Generator, level: float) -> torch.Tensor:
    """Draw the object at pos on top of fresh clutter. Returns (n, 8, 8)."""
    rows = torch.arange(GRID).view(1, GRID, 1) - pos[:, 0].view(-1, 1, 1)
    cols = torch.arange(GRID).view(1, 1, GRID) - pos[:, 1].view(-1, 1, 1)
    inside = (rows >= 0) & (rows < 4) & (cols >= 0) & (cols < 4)
    obj = SHAPE[rows.clamp(0, 3), cols.clamp(0, 3)] * inside
    return obj + clutter(len(pos), gen, level)


def sample_positions(n: int, gen: torch.Generator) -> torch.Tensor:
    return torch.randint(0, MAX_POS + 1, (n, 2), generator=gen)


def sample_actions(n: int, gen: torch.Generator) -> torch.Tensor:
    return torch.randint(0, N_ACTIONS, (n,), generator=gen)


def apply_action(pos: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
    return (pos + ACTIONS[act]).clamp(0, MAX_POS)


def action_condition(act: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.one_hot(act, N_ACTIONS).float()
