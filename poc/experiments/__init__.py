"""Registered experiments for this proof of concept. To add one, write a class and list it here."""

from .base import Experiment
from .by_hand import ByHand
from .collapse_vs_sigreg import CollapseVsSigreg
from .context_masking_ratio import ContextMaskingRatio
from .latent_rollout import LatentRollout
from .pixel_vs_latent_distractors import PixelVsLatentDistractors
from .sigreg_lambda_and_slices import SigregLambdaAndSlices

ALL_EXPERIMENTS: tuple[type[Experiment], ...] = (
    ByHand,
    CollapseVsSigreg,
    PixelVsLatentDistractors,
    SigregLambdaAndSlices,
    ContextMaskingRatio,
    LatentRollout,
)

__all__ = ["ALL_EXPERIMENTS", "Experiment"]
