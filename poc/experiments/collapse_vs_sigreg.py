"""Does naive JEPA collapse on real 8x8 digits, and which anti-collapse choice prevents it?"""

from functools import cache
from typing import Any, ClassVar

from ..jepa.data import DigitData
from ..jepa.trainers import JepaConfig
from .base import Experiment
from .common import digit_report, trained_digits

KINDS = (
    ("naive", "Naive JEPA (no EMA, no regularizer)"),
    ("ema", "I-JEPA (stop-gradient + EMA target)"),
    ("vicreg", "JEPA + VICReg"),
    ("lejepa", "LeJEPA (SIGReg, no EMA)"),
)
STEPS = 400


@cache
def digits() -> DigitData:
    return DigitData()


class CollapseVsSigreg(Experiment):
    name: ClassVar[str] = "02_collapse_vs_sigreg"

    def run(self) -> Any:
        data = digits()
        rows = []
        for kind, label in KINDS:
            model = trained_digits(kind, STEPS)
            rows.append({"kind": kind, "model": label, **digit_report(model.encoder, data)})
        return {
            "steps": STEPS,
            "mask_ratio": 0.5,
            "lam": JepaConfig().lam,
            "n_train": len(data.x_train),
            "n_test": len(data.x_test),
            "chance_accuracy": 0.1,
            "rows": rows,
        }
