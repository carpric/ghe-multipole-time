"""Independent FE reference for conduction and steady eastward flow."""
from argparse import ArgumentParser
from pathlib import Path
import sys

from paths import RESULTS_ROOT

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"directional_reference"))
from solve import fe_run
from settings import PROBES, STEADY


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("level", choices=("fine", "extra"))
    args = parser.parse_args()
    fe_run(args.level, orders=STEADY, velocity=lambda t, case: (STEADY[case], 0.),
           probes=PROBES, switches=(), folder=RESULTS_ROOT/"conduction")
