import numpy as np
import pandas as pd
import pytest

from g07.explain.faithfulness import load_maps, save_maps
from g07.explain.shards import (
    merge_npz,
    merge_tables,
    prepare_shard_dir,
    shard_dir,
    shard_positions,
)


def test_shard_positions_cover_whole_batches():
    n, batch, k = 100, 8, 3
    parts = [shard_positions(n, batch, s, k) for s in range(k)]
    assert np.array_equal(np.sort(np.concatenate(parts)), np.arange(n))
    # every batch of one run is complete in one shard
    for part in parts:
        starts = part[part % batch == 0]
        assert all(set(range(s, min(s + batch, n))) <= set(part) for s in starts)
    with pytest.raises(ValueError):
        shard_positions(10, 8, 2, 3)


def test_merge_maps_in_subset_order(tmp_path):
    ids = [f"img{i}" for i in range(10)]
    maps = np.random.default_rng(0).normal(size=(10, 16, 16))
    for s in range(3):
        pos = shard_positions(len(ids), 2, s, 3)
        part = [ids[p] for p in pos]
        save_maps(prepare_shard_dir(tmp_path, s, part) / "maps_ig.npz", part, maps[pos], pos)
    merged = merge_npz(tmp_path, "maps_ig.npz", ids, 3)
    assert np.allclose(merged["maps"], maps)
    assert np.array_equal(merged["targets"], np.arange(10))
    # saved like a single run, so load_maps finds it
    save_maps(tmp_path / "maps_ig.npz", ids, merged["maps"], merged["targets"])
    assert np.allclose(load_maps(tmp_path / "maps_ig.npz", ids), maps)
    assert merge_npz(tmp_path, "maps_shapley.npz", ids, 3) is None


def test_merge_npz_shared_keys_and_missing_shard(tmp_path):
    ids = ["a", "b", "c"]
    for s, part in enumerate([["a", "c"], ["b"]]):
        values = np.array([[ord(i)] * 3 for i in part])
        np.savez(
            prepare_shard_dir(tmp_path, s, part) / "curves.npz",
            ids=np.asarray(part),
            fractions=np.linspace(0, 1, 3),
            ig_deletion=values,
        )
    merged = merge_npz(tmp_path, "curves.npz", ids, 2, shared_keys=("fractions",))
    assert merged["ig_deletion"][:, 0].tolist() == [ord("a"), ord("b"), ord("c")]
    assert merged["fractions"].shape == (3,)
    (shard_dir(tmp_path, 1) / "curves.npz").unlink()
    with pytest.raises(FileNotFoundError):
        merge_npz(tmp_path, "curves.npz", ids, 2, shared_keys=("fractions",))


def test_merge_tables_keeps_row_order_per_image(tmp_path):
    ids = ["001", "002", "003"]
    parts = {0: ["003", "001"], 1: ["002"]}
    for s, part in parts.items():
        rows = [{"id": i, "label": label} for i in part for label in ("sky", "road")]
        pd.DataFrame(rows).to_csv(prepare_shard_dir(tmp_path, s, part) / "t.csv", index=False)
    table = merge_tables(tmp_path, "t.csv", ids, 2)
    assert table.id.tolist() == ["001", "001", "002", "002", "003", "003"]
    assert table.label.tolist()[:2] == ["sky", "road"]


def test_stale_shard_folder(tmp_path):
    prepare_shard_dir(tmp_path, 0, ["a", "b"])
    prepare_shard_dir(tmp_path, 0, ["a", "b"])
    with pytest.raises(RuntimeError):
        prepare_shard_dir(tmp_path, 0, ["a", "c"])
