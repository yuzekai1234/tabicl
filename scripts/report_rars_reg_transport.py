"""Report paired moment transfer using the identical scoring and promotion rules.

    python scripts/report_rars_reg_transport.py --tag rtrn1
    python scripts/report_rars_reg_transport.py --tag rtrn2 --protocol paper
"""

from _rars_reg_transport import MAIN, MODES
from report_rars_reg_calibration import report
from study_rars_reg_transport import FILES


if __name__ == "__main__":
    report("rtrn", MODES, MAIN, FILES, ("report_rars_reg_transport.py", "report_rars_reg_calibration.py"), __doc__)
