"""Fix the splits of the embedded OSV-5M images -> output/embeddings/splits.parquet.

python scripts/data/make_splits.py --n-val 20000 --seed 42

Columns: id, split, rank, latitude, longitude, country, sequence.
  test   the official test images (own pool, already separated from train by OSV-5M).
         rank = position in a seeded shuffle, rank < N_TEST_SMALL is the small test set
  val    whole image sequences taken from the train pool, fixed size, never part of train
  train  the rest of the train pool, minus a gap of --val-gap-km around the val images.
         rank = position in a seeded shuffle, so rank < N is a nested train set of size N
"""

import argparse

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

import g07.constants as C
from g07.data.osv5m import download_metadata, read_metadata
from g07.sphere import EARTH_RADIUS_KM

COLUMNS = ["id", "latitude", "longitude", "country", "sequence"]


def embedded_ids(split):
    ids = [np.load(path)["ids"] for path in sorted(C.SHARD_DIR.glob(f"{split}_*.npz"))]
    return set(np.concatenate(ids))


def read_split_metadata(split):
    meta = read_metadata(download_metadata(split), usecols=COLUMNS)
    return meta[meta.id.isin(embedded_ids(split))].reset_index(drop=True)


def choose_val(pool, n_val, rng):
    """Whole sequences, so no near duplicate of a val image can be in train."""
    sequences = pool.sequence.drop_duplicates().to_numpy()
    rng.shuffle(sequences)
    sizes = pool.sequence.value_counts().reindex(sequences).to_numpy()
    enough = np.searchsorted(np.cumsum(sizes), n_val) + 1
    return pool[pool.sequence.isin(sequences[:enough])]


# Here I try to get closer to the actual test set, so not only divide by sequence.
def drop_near(train, val, gap_km):
    """Remove train images closer than gap_km to any val image
    (the same rule as for the official test set)."""
    tree = BallTree(np.radians(val[["latitude", "longitude"]].to_numpy()), metric="haversine")
    distance, _ = tree.query(np.radians(train[["latitude", "longitude"]].to_numpy()), k=1)
    return train[distance[:, 0] * EARTH_RADIUS_KM >= gap_km]


def shuffled(df, seed):
    return df.sample(frac=1.0, random_state=seed).assign(rank=lambda d: np.arange(len(d)))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--n-val", type=int, default=C.N_VAL)
    parser.add_argument("--val-gap-km", type=float, default=1.0, help="0 switches the gap off")
    parser.add_argument("--seed", type=int, default=C.SEED)
    args = parser.parse_args()

    pool = read_split_metadata("train")
    val = choose_val(pool, args.n_val, np.random.default_rng(args.seed))
    train = pool[~pool.id.isin(val.id)]
    if args.val_gap_km > 0:
        train = drop_near(train, val, args.val_gap_km)
    test = read_split_metadata("test")

    splits = pd.concat(
        [
            shuffled(train, args.seed).assign(split="train"),
            val.assign(rank=-1, split="val"),
            shuffled(test, args.seed).assign(split="test"),
        ],
        ignore_index=True,
    )
    assert not set(splits[splits.split == "train"].sequence) & set(val.sequence), "sequence leakage"
    path = C.SHARD_DIR.parent / "splits.parquet"
    splits.to_parquet(path, index=False)
    print(splits.split.value_counts().to_dict(), "->", path)


if __name__ == "__main__":
    main()
