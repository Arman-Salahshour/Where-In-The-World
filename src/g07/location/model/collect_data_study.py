"""Collect the runs of the data study of one model into <model folder>/data_study.csv.

python scripts/location/model/collect_data_study.py country_classifier
"""

import argparse

import g07.constants as C
from g07.location.model import data_study


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", help="folder name under output/location, e.g. country_classifier")
    args = parser.parse_args()
    table = data_study.write(C.OUTPUT_DIR / "location" / args.model)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
