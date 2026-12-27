"""How does the share of masked patches change the representation learned by LeJEPA?"""

from typing import Any, ClassVar

from ..jepa.trainers import JepaConfig
from .base import Experiment
from .collapse_vs_sigreg import STEPS, digits
from .common import digit_report, trained_digits

RATIOS = (0.25, 0.5, 0.625, 0.75, 0.875)


class ContextMaskingRatio(Experiment):
    name: ClassVar[str] = "05_context_masking_ratio"

    def run(self) -> Any:
        data = digits()
        rows = []
        for ratio in RATIOS:
            model = trained_digits("lejepa", STEPS, mask_ratio=ratio)
            rows.append(
                {
                    "mask_ratio": ratio,
                    "masked_patches": round(ratio * 16),
                    "visible_patches": 16 - round(ratio * 16),
                    **digit_report(model.encoder, data),
                }
            )
        return {"steps": STEPS, "lam": JepaConfig().lam, "rows": rows}
