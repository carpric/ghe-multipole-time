"""Solve the continuous FE reference or its interval-mean spectral approximation."""

import argparse
from inputs import out, schedule, speed

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("level", choices=["fine", "extra"])
    parser.add_argument(
        "intervals",
        nargs="?",
        type=int,
        choices=[2, 4, 8, 16],
        help="Velocity intervals in the transition. Omit for FE.",
    )
    args = parser.parse_args()
    if args.intervals is None:
        from solve import fe_run

        fe_run(args.level, orders=["ramp"], continuous_x=speed, switches=(1.0, 3.0), folder=out)
    else:
        from run import simulate

        simulate(
            f"ramp-{args.intervals}",
            args.level,
            velocity_intervals=schedule(args.intervals),
            folder=out,
        )
