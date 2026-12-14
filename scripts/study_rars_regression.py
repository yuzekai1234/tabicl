"""Sensitivity to the number or choice of rows, with the fixed primary reader.

    PYTHONPATH=src:.:scripts python scripts/study_rars_regression.py --out eighth --denominator 8
    PYTHONPATH=src:.:scripts python scripts/report_rars_regression.py --study --out eighth \
        --reference frozen_regression --protocols single

Use a different output name for each setting. The Full and Localized
archives are invariant across these sensitivity studies.
"""

from __future__ import annotations

from functools import partial

import catboost

from _rars_reg_data import SEEDS
from _rars_reg_run import arguments, run
from compare_rars_regression import GAIN, RISK_SCALE, SOURCES, quarter


# ---- Change the draw only, without adjusting any other setting
if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.set_defaults(protocols=["single"])
    parser.add_argument("--denominator", type=int, choices=[2, 4, 8], required=True)
    parser.add_argument("--selection", choices=["strata", "uniform"], default="strata")
    args = parser.parse_args()
    options = dict(denominator=args.denominator, selection=args.selection)
    run(args, tuple(map(str, SEEDS)), partial(quarter, **options), SOURCES + ("study_rars_regression.py",),
        dict(gain=GAIN, risk_scale=RISK_SCALE, catboost=catboost.__version__, **options))
