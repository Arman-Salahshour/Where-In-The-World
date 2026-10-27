"""Build the seeded OSV-5M sample: input/osv5m/images/sample/{train,val,test}/ + splits.parquet.

python src/make_sample.py --n-train 4000 --n-val 1000 --n-test 1000 --seed 42 --shards 00

Large samples: add --no-extract. The images stay in their zip files (downloaded in full) and
image_path points into them, so 500k images do not become 500k small files.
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
        "--no-extract", action="store_true", help="keep the images in the zips (large samples)"
    )
    parser.add_argument(
        "--shards", nargs="+", default=list(C.SHARDS), help="e.g. 00 01 (~50k each)"
    )
    parser.add_argument("--test-shards", nargs="+", default=None, help="default: same as --shards")
    args = parser.parse_args()

    splits = build_sample(
        args.n_train,
        args.n_val,
        args.n_test,
        args.seed,
        tuple(args.shards),
        extract=not args.no_extract,
        test_shards=args.test_shards,
    )
    print(splits.split.value_counts().to_dict(), "->", C.SPLITS_PATH)


if __name__ == "__main__":
    main()
