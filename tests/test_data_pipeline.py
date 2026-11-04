"""Data pipeline on fake local data (no network, no GeoCLIP)."""

import io
import zipfile

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
from PIL import Image

import g07.constants as C
import g07.interfaces as I
from g07.data import osv5m as data
from g07.data.embeddings import load_embedding_set
from g07.data.encoder import GeoEncoder


@pytest.fixture
def shards(tmp_path):
    """Two fake shards and a splits.parquet: 12 train, 3 val and 5 test images."""
    rng = np.random.default_rng(0)
    ids = [f"{i:03d}" for i in range(20)]  # leading zeros, like real ids
    vectors = rng.normal(size=(20, 4)).astype(np.float16)
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    for name, rows in (("train_00", slice(0, 15)), ("test_00", slice(15, 20))):
        np.savez(shard_dir / f"{name}.npz", ids=np.array(ids[rows]), embeddings=vectors[rows])
    pd.DataFrame(
        {
            "id": ids,
            "split": ["train"] * 12 + ["val"] * 3 + ["test"] * 5,
            "rank": [*range(12), *range(3), *range(5)],
            "latitude": np.arange(20.0),
            "longitude": np.arange(20.0) * 2,
            "country": ["NO"] * 19 + [None],
            "sequence": "s",
        }
    ).to_parquet(tmp_path / "splits.parquet")
    return shard_dir, tmp_path / "splits.parquet", vectors


def _load(shards, **kwargs):
    shard_dir, splits_path, _ = shards
    return load_embedding_set(shard_dir=shard_dir, splits_path=splits_path, **kwargs)


def test_loader_takes_the_first_images_of_each_split(shards):
    emb = _load(shards, n_train=5, n_val=2, n_test=3)
    assert [emb.split.count(s) for s in I.SPLITS] == [5, 2, 3]
    assert emb.ids[0] == "000"  # leading zeros survive
    assert np.allclose(emb.embeddings[0], shards[2][0].astype(np.float32))


def test_a_smaller_train_set_is_part_of_a_larger_one(shards):
    small = set(_load(shards, n_train=3, n_val=0, n_test=0).ids)
    large = set(_load(shards, n_train=8, n_val=0, n_test=0).ids)
    assert small < large


def test_none_means_all_and_zero_means_none(shards):
    assert len(_load(shards, n_train=None, n_val=None, n_test=None)) == 20
    only_test = _load(shards, n_train=0, n_val=0, n_test=None)
    assert set(only_test.split) == {"test"}
    assert only_test.country.count("") == 1  # the unknown country becomes ""


def test_missing_shards_raise_instead_of_returning_less(shards):
    shard_dir, splits_path, _ = shards
    (shard_dir / "test_00.npz").unlink()
    with pytest.raises(FileNotFoundError, match="embeddings are not in"):
        load_embedding_set(None, None, None, shard_dir=shard_dir, splits_path=splits_path)


def _fake_test_zip(root, n=6):
    """images/test/00.zip with n small jpgs, laid out like the Hub repo."""
    rng = np.random.default_rng(0)
    ids = [f"te{i}" for i in range(n)]
    (root / "images" / "test").mkdir(parents=True)
    with zipfile.ZipFile(root / "images" / "test" / "00.zip", "w") as zf:
        for i in ids:
            buf = io.BytesIO()
            Image.fromarray(rng.integers(0, 255, (40, 60, 3), dtype=np.uint8)).save(buf, "JPEG")
            zf.writestr(f"00/{i}.jpg", buf.getvalue())
    return ids


def test_loader_reads_test_images_from_the_zip(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "OSV5M", tmp_path)
    ids = _fake_test_zip(tmp_path)
    splits = pd.DataFrame(
        {
            "id": ids,
            "split": "test",
            "image_path": [f"images/test/00.zip::00/{i}.jpg" for i in ids],
        }
    )
    images, got = next(iter(data.make_loader(splits, "test", batch_size=4, num_workers=0)))
    assert images.shape == (4, 3, 224, 224)
    assert images.min() >= 0.0 and images.max() <= 1.0
    assert list(got) == ids[:4]


class _MeanPool(nn.Module):
    """Stand-in for GeoCLIP's image tower: (B, 3, H, W) -> (B, 3)."""

    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(1))

    def forward(self, x):
        return self.scale * x.mean(dim=(2, 3))


def test_geo_encoder_normalizes_once_and_passes_gradients():
    enc = GeoEncoder(_MeanPool())
    x = torch.rand(2, 3, 8, 8, requires_grad=True)

    mean, std = torch.tensor(C.CLIP_MEAN), torch.tensor(C.CLIP_STD)
    expected = (x.mean(dim=(2, 3)) - mean) / std
    out = enc(x)
    assert torch.allclose(out, expected, atol=1e-5)

    out.sum().backward()
    assert x.grad is not None and x.grad.abs().sum() > 0
    assert not any(p.requires_grad for p in enc.parameters())


def test_embeddings_follow_the_contract(tmp_path):
    emb = I.EmbeddingSet(
        ids=["a", "b", "c"],
        embeddings=np.arange(12).reshape(3, 4),
        lat=[59.9, 48.9, 35.7],
        lon=[10.7, 2.3, 139.7],
        country=["NO", "", "JP"],
        split=["train", "val", "test"],
    )
    emb.save(tmp_path / "e.npz")
    back = I.EmbeddingSet.load(tmp_path / "e.npz")

    assert back.ids == ["a", "b", "c"]
    assert back.country == ["NO", "", "JP"]
    assert back.select("val").ids == ["b"]
    assert np.allclose(back.select("test").embeddings, [8, 9, 10, 11])


def test_embeddings_land_in_output():
    assert C.SHARD_DIR.is_relative_to(C.OUTPUT_DIR)
    assert C.SHARD_SPLITS_PATH.is_relative_to(C.OUTPUT_DIR)
    assert C.SHARD_SPLITS_PATH.suffix == ".parquet"
