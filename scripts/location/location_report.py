"""Tables and plots of the location models from the run log (output/location/runs.csv).

python scripts/location_report.py                       the data set with most training images
python scripts/location_report.py --data geoclip_510k   a given data set
"""

import argparse
from pathlib import Path

from g07.location.report import build_report
from g07.location.runlog import RUNS_PATH


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--runs", type=Path, default=RUNS_PATH, help="the run log")
    parser.add_argument("--data", default=None, help="name of the embeddings file without .npz")
    args = parser.parse_args()

    out = build_report(args.runs, data=args.data)
    print((out / "report.md").read_text())
    print("->", out)


if __name__ == "__main__":
    main()
