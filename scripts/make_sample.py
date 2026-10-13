"""Build the seeded OSV-5M sample: input/osv5m/images/sample/{train,val,test}/ + splits.parquet.

python src/make_sample.py --n-train 4000 --n-val 1000 --n-test 1000 --seed 42 --shards 00
"""

import argparse

import g07.constants as C
from g07.data.osv5m import build_sample


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--n-train", type=int, default=C.N_TRAIN)
    parser.add_argument("--n-val", type=int, default=C.N_VAL)
    parser.add_argument("--n-test", type=int, default=C.N_TEST)
    parser.add_argument("--seed", type=int, default=C.SEED)
    parser.add_argument(
        "--shards", nargs="+", default=list(C.SHARDS), help="e.g. 00 01 (~50k each)"
    )
    args = parser.parse_args()

    splits = build_sample(args.n_train, args.n_val, args.n_test, args.seed, tuple(args.shards))
    print(splits.split.value_counts().to_dict(), "->", C.SPLITS_PATH)


if __name__ == "__main__":
    main()
