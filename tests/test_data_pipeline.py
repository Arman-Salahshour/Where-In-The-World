"""Data sample + embedding pipeline, on a fake local copy of OSV-5M (no network, no GeoCLIP)."""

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
from g07.data.encoder import GeoEncoder, embed_sample, save_embeddings, to_embedding_set


def _fake_osv5m(root, n_train=60, n_test=30):
    """train/test CSVs and one image zip per split, laid out like the Hub repo."""
    rng = np.random.default_rng(0)
    for split, n in [("train", n_train), ("test", n_test)]:
        ids = [f"{split[:2]}{i}" for i in range(n)]
        pd.DataFrame(
            {
                "id": ids,
                "latitude": rng.uniform(-60, 70, n),
                "longitude": rng.uniform(-170, 170, n),
                "country": rng.choice(["NO", "FR", "JP"], n),
                # 3 images per sequence
                "sequence": [f"s{i // 3}" for i in range(n)],
            }
        ).to_csv(root / f"{split}.csv", index=False)
        (root / "images" / split).mkdir(parents=True)
        with zipfile.ZipFile(root / "images" / split / "00.zip", "w") as zf:
            # a few rows without an image, like a real shard
            for i in ids[: n - 5]:
                buf = io.BytesIO()
                Image.fromarray(rng.integers(0, 255, (40, 60, 3), dtype=np.uint8)).save(buf, "JPEG")
                zf.writestr(f"00/{i}.jpg", buf.getvalue())


@pytest.fixture
def osv5m(tmp_path, monkeypatch):
    root = tmp_path / "osv5m"
    root.mkdir()
    _fake_osv5m(root)
    monkeypatch.setattr(C, "OSV5M", root)
    monkeypatch.setattr(C, "SAMPLE_DIR", root / "images" / "sample")
    monkeypatch.setattr(C, "SPLITS_PATH", root / "images" / "sample" / "splits.parquet")
    return root


def test_build_sample_is_valid_and_reproducible(osv5m):
    splits = data.build_sample(n_train=20, n_val=5, n_test=6, seed=0, shards=("00",))

    tr, va = splits[splits.split == "train"], splits[splits.split == "val"]
    assert not set(tr.sequence) & set(va.sequence)
    assert (splits.split == "test").sum() == 6
    assert all((osv5m / p).exists() for p in splits.image_path)
    assert data.load_splits().id.tolist() == splits.id.tolist()

    again = data.build_sample(n_train=20, n_val=5, n_test=6, seed=0, shards=("00",))
    assert again.id.tolist() == splits.id.tolist()


def test_loader_gives_unnormalized_224_images(osv5m):
    splits = data.build_sample(n_train=8, n_val=2, n_test=4, seed=0, shards=("00",))
    images, ids = next(iter(data.make_loader(splits, "test", batch_size=4, num_workers=0)))
    assert images.shape == (4, 3, 224, 224)
    assert images.min() >= 0.0 and images.max() <= 1.0
    assert len(ids) == 4


def test_relative_paths_handles_old_full_paths():
    paths = pd.Series(["datasets/osv5m/images/sample/train/1.jpg", "images/sample/val/2.jpg"])
    assert data.relative_paths(paths).tolist() == [
        "images/sample/train/1.jpg",
        "images/sample/val/2.jpg",
    ]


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
    splits = pd.DataFrame(
        {
            "id": ["a", "b", "c"],
            "split": ["train", "val", "test"],
            "latitude": [59.9, 48.9, 35.7],
            "longitude": [10.7, 2.3, 139.7],
            "country": ["NO", None, "JP"],
        }
    )
    outs = {
        s: {"ids": [i], "embeddings": torch.full((1, 4), float(k))}
        for k, (s, i) in enumerate(zip(splits.split, splits.id, strict=True))
    }
    emb = to_embedding_set(outs, splits)
    emb.save(tmp_path / "e.npz")
    back = I.EmbeddingSet.load(tmp_path / "e.npz")

    assert back.ids == ["a", "b", "c"]
    assert back.country == ["NO", "", "JP"]  # unknown country -> ""
    assert back.select("val").ids == ["b"]
    assert np.allclose(back.select("test").embeddings, 2.0)


def test_data_lands_in_input_and_embeddings_in_output():
    assert C.SPLITS_PATH.is_relative_to(C.INPUT_DIR)
    assert C.EMBEDDINGS_PATH.is_relative_to(C.OUTPUT_DIR)
    assert C.EMBEDDINGS_PATH.suffix == ".npz"


def test_sample_to_embedding_set_end_to_end(osv5m, tmp_path):
    """make data -> make embeddings, with a stand-in encoder: a valid EmbeddingSet on disk."""
    splits = data.build_sample(n_train=8, n_val=2, n_test=4, seed=0, shards=("00",))
    emb, info = embed_sample(GeoEncoder(_MeanPool()), splits, batch_size=4, num_workers=0)
    path = tmp_path / "embeddings" / "geoclip.npz"
    save_embeddings(emb, info, path)

    back = I.EmbeddingSet.load(path)
    assert sorted(back.ids) == sorted(splits.id)
    for s in I.SPLITS:
        assert set(back.select(s).ids) == set(splits[splits.split == s].id)
    meta = splits.set_index("id").loc[back.ids]
    assert np.allclose(back.lat, meta.latitude) and np.allclose(back.lon, meta.longitude)
    assert back.country == meta.country.tolist()
    assert path.with_suffix(".json").exists()
    assert all(sec > 0 for sec in info["seconds_per_image"].values())
