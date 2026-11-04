"""Load the sharded embeddings as one EmbeddingSet.

    data = load_embedding_set(n_train=500_000)

Reads output/embeddings/splits.parquet (made by scripts/data/make_splits.py) and the shards
output/embeddings/shards/*.npz (made by scripts/data/embed_shards.py). Val and test are always the
same images. The first N images of a split are the images with rank < N, so a smaller set is part
of a larger one.
"""

import numpy as np
import pandas as pd

import g07.constants as C
import g07.interfaces as I


def select_rows(splits, n_train, n_val, n_test):
    """The wanted rows of splits.parquet: the first n images of each split (None means all)."""

    def first(split, n):
        rows = splits[splits.split == split]
        return rows if n is None else rows[rows["rank"] < n]

    parts = (first("train", n_train), first("val", n_val), first("test", n_test))
    return pd.concat(parts, ignore_index=True)


def load_embedding_set(
    n_train,
    n_val=None,
    n_test=C.N_TEST_SMALL,
    shard_dir=C.SHARD_DIR,
    splits_path=C.SHARD_SPLITS_PATH,
):
    """EmbeddingSet with the first n_train train, n_val val and n_test test images (None = all)."""
    rows = select_rows(pd.read_parquet(splits_path), n_train, n_val, n_test)
    position = pd.Index(rows["id"])
    assert position.is_unique, "an image id appears twice in the splits"

    embeddings, found = None, np.zeros(len(rows), dtype=bool)
    for path in sorted(shard_dir.glob("*.npz")):
        with np.load(path) as shard:  # only the wanted rows are kept, so memory is n_rows x 512
            row = position.get_indexer(shard["ids"])
            keep = row >= 0
            if embeddings is None:
                embeddings = np.zeros((len(rows), shard["embeddings"].shape[1]), dtype=np.float32)
            embeddings[row[keep]] = shard["embeddings"][keep]
            found[row[keep]] = True
    if embeddings is None or not found.all():
        missing = (~found).sum()
        raise FileNotFoundError(f"{missing} of {len(rows)} embeddings are not in {shard_dir}")

    return I.EmbeddingSet(
        ids=rows["id"].tolist(),
        embeddings=embeddings,
        lat=rows["latitude"].to_numpy(),
        lon=rows["longitude"].to_numpy(),
        country=rows["country"].fillna("").tolist(),
        split=rows["split"].tolist(),
    )
