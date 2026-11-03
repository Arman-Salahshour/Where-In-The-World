"""Embed whole OSV-5M image shards with the frozen GeoCLIP encoder.

python scripts/data/embed_shards.py --split test --shard 00 --check

Writes output/embeddings/shards/<split>_<shard>.npz (ids, float16 embeddings). A finished shard is
skipped, so the script can be restarted. The zip is deleted afterwards unless --keep-zip is given.
"""

import argparse
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

import g07.constants as C
from g07.data.encoder import check_preprocessing, geo_encoding, load_geo_encoder
from g07.data.osv5m import download_images, list_shard, make_loader


def shard_frame(split, shard):
    """One row per image of the shard, in the format that make_loader expects."""
    zf, members = list_shard(split, shard)
    zf.close()
    zip_rel = f"images/{split}/{shard}.zip"
    return pd.DataFrame(
        {
            "id": list(members),
            "image_path": [f"{zip_rel}::{name}" for name in members.values()],
            "split": "shard",
        }
    )


def check_zip(encoder, zip_path):
    """Preprocessing check on the first image of the zip (it has to be a real file for PIL)."""
    with zipfile.ZipFile(zip_path) as zf, tempfile.TemporaryDirectory() as tmp:
        first = next(n for n in zf.namelist() if n.endswith(".jpg"))
        image = Path(tmp) / "check.jpg"
        image.write_bytes(zf.read(first))
        similarity = check_preprocessing(encoder, image)
    assert similarity > 0.99, f"preprocessing does not match GeoCLIP (cosine {similarity:.4f})"


def embed_shard(encoder, split, shard, batch_size, keep_zip, check):
    out = C.SHARD_DIR / f"{split}_{shard}.npz"
    if out.exists():
        print("skip", out.name)
        return

    zip_path = C.OSV5M / "images" / split / f"{shard}.zip"
    if not zip_path.exists():
        download_images(split, shard)
    if check:
        check_zip(encoder, zip_path)

    result = geo_encoding(encoder, make_loader(shard_frame(split, shard), "shard", batch_size))

    C.SHARD_DIR.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")  # a killed job must not leave a half written shard
    with open(tmp, "wb") as f:
        np.savez(
            f,
            ids=np.array(result["ids"]),
            embeddings=result["embeddings"].numpy().astype(np.float16),
        )
    tmp.replace(out)

    if not keep_zip:
        zip_path.unlink()
    seconds = result["seconds_per_image"]
    print(f"{out.name}: {len(result['ids'])} images, {seconds * 1000:.1f} ms/image")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--split", choices=("train", "test"), required=True)
    parser.add_argument("--shard", required=True, help="e.g. 00")
    parser.add_argument("--batch-size", type=int, default=C.BATCH_SIZE)
    parser.add_argument("--keep-zip", action="store_true")
    parser.add_argument(
        "--check", action="store_true", help="check the preprocessing on the first image"
    )
    args = parser.parse_args()

    embed_shard(
        load_geo_encoder(), args.split, args.shard, args.batch_size, args.keep_zip, args.check
    )


if __name__ == "__main__":
    main()
