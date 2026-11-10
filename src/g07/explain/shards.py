"""Split the per-image work of the explainability scripts over several GPU jobs (Slurm array).

A shard gets whole batches: batch b of the run goes to shard b % n_shards. Shapley seeds its
orderings once per batch, so the shards compute the same maps as one job would.
Shard s writes to <out>/shards/<s>/; `--merge` puts the parts back in subset order.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

import g07.interfaces as I


def add_shard_args(parser):
    """--shard, --n-shards and --merge, the same in every script."""
    parser.add_argument("--shard", type=int, default=None, help="this job's part (array index)")
    parser.add_argument("--n-shards", type=int, default=1, help="number of parts")
    parser.add_argument("--merge", action="store_true", help="combine the --n-shards parts")


def check_shard_args(parser, args):
    if args.merge and args.shard is not None:
        parser.error("--merge combines the shards, it takes no --shard")
    if args.shard is not None and not 0 <= args.shard < args.n_shards:
        parser.error(f"--shard must be in 0..{args.n_shards - 1}")


def shard_positions(n, batch_size, shard, n_shards):
    """Positions (into the n images) of one shard's images, in order."""
    if not 0 <= shard < n_shards:
        raise ValueError(f"shard {shard} is not in 0..{n_shards - 1}")
    starts = range(0, n, batch_size)
    pos = [
        p
        for b, start in enumerate(starts)
        if b % n_shards == shard
        for p in range(start, min(start + batch_size, n))
    ]
    if not pos:
        raise ValueError(f"shard {shard} has no images: fewer than {n_shards} batches of {n}")
    return np.asarray(pos, dtype=int)


def shard_dir(out, shard):
    return out / "shards" / str(shard)


def prepare_shard_dir(out, shard, ids):
    """Shard folder for these ids. Its cached files are only valid for the same ids."""
    path = shard_dir(out, shard)
    path.mkdir(parents=True, exist_ok=True)
    ids_file = path / "ids.json"
    if ids_file.exists() and json.loads(ids_file.read_text()) != list(ids):
        raise RuntimeError(f"{path} belongs to other images (other --n-shards?): delete it")
    ids_file.write_text(json.dumps(list(ids)))
    return path


def _paths(out, filename, n_shards):
    paths = [shard_dir(out, s) / filename for s in range(n_shards)]
    missing = [s for s, p in enumerate(paths) if not p.exists()]
    return paths, missing


def _check_cover(found, ids, what):
    missing = set(ids) - set(found)
    if missing:
        raise FileNotFoundError(f"{what}: {len(missing)} images missing in the shards")


def merge_npz(out, filename, ids, n_shards, shared_keys=()):
    """
    npz with an `ids` array from every shard -> {key: array in `ids` order}.
    shared_keys (the curve fractions) are the same in every shard and taken from the first.
    None if no shard has the file (a method that was not run), error if only some have it.
    """
    paths, missing = _paths(out, filename, n_shards)
    if len(missing) == n_shards:
        return None
    if missing:
        raise FileNotFoundError(f"{filename} missing in shards {missing}")

    found, shared = {}, {}
    for path in paths:
        with np.load(path) as f:
            part_ids = f["ids"].tolist()
            for key in f.files:
                if key == "ids":
                    continue
                if key in shared_keys:
                    shared.setdefault(key, f[key])
                    continue
                for i, v in zip(part_ids, f[key], strict=True):
                    found.setdefault(i, {})[key] = v
    _check_cover(found, ids, filename)
    keys = next(iter(found.values())).keys()
    merged = {k: np.stack([found[i][k] for i in ids]) for k in keys}
    return {**merged, **shared}


def merge_tables(out, filename, ids, n_shards):
    """CSV with an `id` column from every shard, rows in `ids` order (row order per image kept)."""
    paths, missing = _paths(out, filename, n_shards)
    if missing:
        raise FileNotFoundError(f"{filename} missing in shards {missing}")
    table = pd.concat([pd.read_csv(p, dtype={"id": str}) for p in paths], ignore_index=True)
    order = {i: p for p, i in enumerate(ids)}
    table = table[table.id.isin(order)]
    return table.sort_values("id", key=lambda c: c.map(order), kind="stable").reset_index(drop=True)


def merge_boxes(out, ids, n_shards):
    """boxes.json (J1 ImageBoxes) of every shard, in `ids` order."""
    paths, missing = _paths(out, "boxes.json", n_shards)
    if missing:
        raise FileNotFoundError(f"boxes.json missing in shards {missing}")
    found = {b.image_id: b for p in paths for b in I.load_boxes(p)}
    _check_cover(found, ids, "boxes.json")
    return [found[i] for i in ids]
