"""
OSV-5M

build a seeded train/val/test sample and serve it to PyTorch.
Only what the sample needs is read from the Hub: the index of each image zip, the sampled
images, and the CSV rows of the shards in use. Zips or CSVs already in input/osv5m/ are read
locally instead.
"""

import io
import os
import shutil
import zipfile
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import InterpolationMode, v2
from tqdm import tqdm

import g07.constants as C
import g07.interfaces as I
from g07.utils import n_cpus

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")  # plain HTTP downloads: Xet needs extra temp space
from huggingface_hub import HfFileSystem, hf_hub_download  # noqa: E402

# Reading from the Hub (or local copies)


def read_metadata(path, **kwargs):
    return pd.read_csv(path, dtype={"id": str, "creator_id": str}, **kwargs)


def download_metadata(split):
    """Full <split>.csv into input/osv5m/ (test.csv 116 MB, train.csv 2.9 GB). Used by the EDA."""
    return hf_hub_download(
        repo_id=C.HF_REPO_ID, filename=f"{split}.csv", repo_type="dataset", local_dir=C.OSV5M
    )


def download_images(split, shard):
    """Full image shard (~2.5 GB). Only needed for large samples; small ones stream from the Hub."""
    return hf_hub_download(
        repo_id=C.HF_REPO_ID,
        filename=f"images/{split}/{shard}.zip",
        repo_type="dataset",
        local_dir=C.OSV5M,
    )


def open_file(rel_path, block_size=2**20):
    """Open e.g. 'images/train/00.zip': the local copy if present, else stream it from the Hub."""
    local = C.OSV5M / rel_path
    if local.exists():
        return open(local, "rb")  # noqa: SIM115 (the caller closes it)
    return HfFileSystem().open(f"{C.HF_ROOT}/{rel_path}", "rb", block_size=block_size)


def list_shard(split, shard):
    """Open one image zip and map image id -> zip member, e.g. '123' -> '00/123.jpg'.
    Only the zip index is read; images are read later, one by one."""
    zf = zipfile.ZipFile(open_file(f"images/{split}/{shard}.zip", block_size=2**18))
    return zf, {Path(n).stem: n for n in zf.namelist() if n.endswith(".jpg")}


def metadata_rows(split, ids, shards):
    """CSV rows of the given ids. Streams <split>.csv in chunks, stops once all ids are found,
    and caches the result as input/osv5m/<split>_shards_<..>.csv."""
    cache = C.OSV5M / f"{split}_shards_{'-'.join(shards)}.csv"
    if cache.exists():
        return read_metadata(cache)

    found, rows = set(), []
    with open_file(f"{split}.csv", block_size=2**24) as f:
        for chunk in tqdm(read_metadata(f, chunksize=100_000), desc=f"{split}.csv", unit="chunk"):
            chunk = chunk[chunk.id.isin(ids)]
            rows.append(chunk)
            found.update(chunk.id)
            if len(found) == len(ids):
                break

    df = pd.concat(rows, ignore_index=True)
    df.to_csv(cache, index=False)
    return df


_ZIPS = {}


def read_image(rel_path):
    """Open an image given as 'images/..jpg' (a normal file) or as
    'images/train/00.zip::00/123.jpg' (a member of a zip, read without extracting).
    Every process opens its own ZipFile, because DataLoader workers must not share a file handle."""
    if "::" not in rel_path:
        return Image.open(C.OSV5M / rel_path)
    zip_rel, member = rel_path.split("::")
    key = (os.getpid(), zip_rel)
    if key not in _ZIPS:
        _ZIPS[key] = zipfile.ZipFile(C.OSV5M / zip_rel)
    return Image.open(io.BytesIO(_ZIPS[key].read(member)))


# Sample and split


def make_split(train_df, test_df, train_ids, test_ids, n_train, n_val, n_test, seed=C.SEED):
    """Sample from the images we have. train/val are split by sequence (no near-duplicates across
    them), test comes from the official test set."""
    train_pool = train_df[train_df.id.isin(train_ids)]
    test_pool = test_df[test_df.id.isin(test_ids)]

    pool = train_pool.sample(n_train + n_val, random_state=seed)
    gss = GroupShuffleSplit(n_splits=1, test_size=n_val / (n_train + n_val), random_state=seed)
    train_idx, val_idx = next(gss.split(pool, groups=pool["sequence"]))

    train = pool.iloc[train_idx].assign(split="train")
    val = pool.iloc[val_idx].assign(split="val")
    test = test_pool.sample(n_test, random_state=seed).assign(split="test")

    return pd.concat([train, val, test], ignore_index=True)


def check_splits(splits, n_test):
    tr = splits[splits.split == "train"]
    va = splits[splits.split == "val"]
    assert not set(tr.sequence) & set(va.sequence), "sequence leakage between train and val"
    assert (splits.split == "test").sum() == n_test, "wrong number of test images"


def extract_samples(splits, members, zips):
    """Write the sampled images to SAMPLE_DIR/<split>/<id>.jpg, reading only those zip members."""
    shutil.rmtree(C.SAMPLE_DIR, ignore_errors=True)  # start clean: the folder matches the splits
    for s in I.SPLITS:
        os.makedirs(C.SAMPLE_DIR / s, exist_ok=True)

    new_paths = []
    for _, row in tqdm(splits.iterrows(), total=len(splits), desc="images"):
        zip_rel, name = members[row["id"]]
        dst = C.SAMPLE_DIR / row["split"] / f"{row['id']}.jpg"
        dst.write_bytes(zips[zip_rel].read(name))
        new_paths.append(str(dst.relative_to(C.OSV5M)))  # relative, so the data folder can move
    splits["image_path"] = new_paths

    assert all((C.OSV5M / p).exists() for p in splits["image_path"]), "missing images"
    return splits


def locate_samples(splits, members):
    """Large samples: extract nothing. image_path becomes 'zip path::member', and the zips that
    are needed are downloaded in full (about 2.5 GB each) so that reading is fast."""
    splits["image_path"] = [f"{members[i][0]}::{members[i][1]}" for i in splits["id"]]
    for zip_rel in sorted({p.split("::")[0] for p in splits["image_path"]}):
        if not (C.OSV5M / zip_rel).exists():
            _, split, shard = zip_rel.removesuffix(".zip").split("/")  # images/train/00.zip
            print("downloading", zip_rel)
            download_images(split, shard)
    return splits


def build_sample(
    n_train=C.N_TRAIN,
    n_val=C.N_VAL,
    n_test=C.N_TEST,
    seed=C.SEED,
    shards=C.SHARDS,
    extract=True,
    test_shards=None,
):
    """Full pipeline: index the zips -> metadata -> split -> extract the sampled images -> parquet.
    Same seed and shards give the same sample."""
    C.OSV5M.mkdir(parents=True, exist_ok=True)

    shard_lists = {"train": tuple(shards), "test": tuple(test_shards or shards)}

    zips, members, ids = {}, {}, {"train": set(), "test": set()}
    for split, split_shards in shard_lists.items():
        for shard in split_shards:
            zip_rel = f"images/{split}/{shard}.zip"
            zips[zip_rel], names = list_shard(split, shard)
            members.update({i: (zip_rel, n) for i, n in names.items()})
            ids[split] |= set(names)

    train_df = metadata_rows("train", ids["train"], shard_lists["train"])
    test_df = metadata_rows("test", ids["test"], shard_lists["test"])
    args = (train_df, test_df, ids["train"], ids["test"], n_train, n_val, n_test, seed)
    splits = make_split(*args)

    check_splits(splits, n_test)
    assert splits.equals(make_split(*args)), "not reproducible"

    if extract:  # noqa: SIM108
        splits = extract_samples(splits, members, zips)
    else:
        splits = locate_samples(splits, members)
    for zf in zips.values():
        zf.close()

    C.SPLITS_PATH.parent.mkdir(parents=True, exist_ok=True)
    splits.to_parquet(C.SPLITS_PATH, index=False)

    return splits


def relative_paths(paths):
    return paths.str.replace(r"^.*?osv5m/", "", regex=True)  # 'x/osv5m/images/..' -> 'images/..'


def load_splits():
    splits = pd.read_parquet(C.SPLITS_PATH)
    splits["image_path"] = relative_paths(splits["image_path"])  # older files stored full paths
    return splits


# PyTorch
# Geometry only: 224x224 RGB in [0, 1]. CLIP normalization happens inside GeoEncoder,
# so saliency, deletion/insertion and plotting all work in plain pixel space.
image_transforms = v2.Compose(
    [
        v2.Resize(224, interpolation=InterpolationMode.BICUBIC, antialias=True),
        v2.CenterCrop(224),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
    ]
)


def load_image(path):
    return image_transforms(Image.open(path).convert("RGB"))


class OSVDataset(Dataset):
    """Yields (image (3, 224, 224) in [0, 1], id) for one split."""

    def __init__(self, splits, split):
        self.df = splits[splits.split == split]

    def __len__(self):
        return len(self.df)

    def __getitem__(self, key):
        row = self.df.iloc[key]
        return image_transforms(read_image(row["image_path"]).convert("RGB")), row["id"]


def make_loader(splits, split, batch_size=C.BATCH_SIZE, shuffle=False, num_workers=None):
    return DataLoader(
        OSVDataset(splits, split),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=n_cpus() if num_workers is None else num_workers,
        pin_memory=torch.cuda.is_available(),
    )
