"""How sensitive is LeJEPA to its single trade-off lambda and to the number of slices?"""

from typing import Any, ClassVar

from ..jepa.trainers import JepaConfig
from .base import Experiment
from .collapse_vs_sigreg import STEPS, digits
from .common import digit_report, trained_digits

LAMBDAS = (0.0, 0.01, 0.05, 0.2, 0.5, 1.0)
SLICES = (4, 16, 64, 256)
SLICE_LAMBDA = 0.05


class SigregLambdaAndSlices(Experiment):
    name: ClassVar[str] = "04_sigreg_lambda_and_slices"

    def run(self) -> Any:
        data = digits()
        lam_rows = []
        for lam in LAMBDAS:
            kind = "naive" if lam == 0.0 else "lejepa"
            model = trained_digits(kind, STEPS, lam=lam)
            lam_rows.append({"lam": lam, **digit_report(model.encoder, data)})
        slice_rows = []
        for m in SLICES:
            model = trained_digits("lejepa", STEPS, lam=SLICE_LAMBDA, n_slices=m)
            slice_rows.append({"slices": m, **digit_report(model.encoder, data)})
        return {
            "steps": STEPS,
            "slice_lambda": SLICE_LAMBDA,
            "lambda_slices": JepaConfig().n_slices,
            "lambda_rows": lam_rows,
            "slice_rows": slice_rows,
        }
