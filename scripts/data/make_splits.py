"""Fix the splits of the embedded OSV-5M images -> output/embeddings/splits.parquet.

python scripts/data/make_splits.py --n-val 20000 --seed 42

Columns: id, split, rank, latitude, longitude, country, sequence, image_path.
  test   the official test images (own pool, already separated from train by OSV-5M).
         rank = position in a seeded shuffle, rank < N_TEST_SMALL is the small test set.
         image_path = 'images/test/NN.zip::member' (the test zips stay on disk)
  val    whole image sequences taken from the train pool, fixed size, never part of train
  train  the rest of the train pool, minus a gap of --val-gap-km around the val images.
         rank = position in a seeded shuffle, so rank < N is a nested train set of size N
"""

import argparse

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

import g07.constants as C
from g07.data.osv5m import download_images, download_metadata, list_shard, read_metadata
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


def drop_near(train, val, gap_km):
    """Remove train images closer than gap_km to any val image, as OSV-5M did for its test set."""
    tree = BallTree(np.radians(val[["latitude", "longitude"]].to_numpy()), metric="haversine")
    distance, _ = tree.query(np.radians(train[["latitude", "longitude"]].to_numpy()), k=1)
    return train[distance[:, 0] * EARTH_RADIUS_KM >= gap_km]


def shuffled(df, seed):
    return df.sample(frac=1.0, random_state=seed).assign(rank=lambda d: np.arange(len(d)))


def test_image_paths(shards):
    """image_path of every test image: 'images/test/00.zip::<member>' (these zips stay on disk)."""
    paths = {}
    for shard in shards:
        zip_rel = f"images/test/{shard}.zip"
        if not (C.OSV5M / zip_rel).exists():
            download_images("test", shard)
        zf, members = list_shard("test", shard)
        zf.close()
        paths.update({i: f"{zip_rel}::{name}" for i, name in members.items()})
    return paths


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--n-val", type=int, default=C.N_VAL_FIXED)
    parser.add_argument("--val-gap-km", type=float, default=C.VAL_GAP_KM, help="0 switches it off")
    parser.add_argument("--seed", type=int, default=C.SEED)
    args = parser.parse_args()

    pool = read_split_metadata("train")
    val = choose_val(pool, args.n_val, np.random.default_rng(args.seed))
    train = pool[~pool.id.isin(val.id)]
    if args.val_gap_km > 0:
        n_before = len(train)
        train = drop_near(train, val, args.val_gap_km)
        print(f"removed {n_before - len(train)} train images within {args.val_gap_km} km of val")

    test = read_split_metadata("test")
    shards = sorted(p.stem.split("_")[1] for p in C.SHARD_DIR.glob("test_*.npz"))
    test = test.assign(image_path=test["id"].map(test_image_paths(shards)))

    splits = pd.concat(
        [
            shuffled(train, args.seed).assign(split="train"),
            shuffled(val, args.seed).assign(split="val"),
            shuffled(test, args.seed).assign(split="test"),
        ],
        ignore_index=True,
    )
    assert not set(splits[splits.split == "train"].sequence) & set(val.sequence), "sequence leakage"
    C.SHARD_SPLITS_PATH.parent.mkdir(parents=True, exist_ok=True)
    splits.to_parquet(C.SHARD_SPLITS_PATH, index=False)
    print(splits.split.value_counts().to_dict(), "->", C.SHARD_SPLITS_PATH)


if __name__ == "__main__":
    main()
