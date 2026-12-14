"""Report the query-only calibration comparison on A800.

    python scripts/report_rars_reg_refit.py --tag rprf1
    python scripts/report_rars_reg_refit.py --tag rprf2 --protocol paper
"""

from report_rars_reg_calibration import report
from study_rars_reg_refit import FILES, MAIN, MODES


if __name__ == "__main__":
    report("rprf", MODES, MAIN, FILES, ("report_rars_reg_refit.py", "report_rars_reg_calibration.py"), __doc__)
