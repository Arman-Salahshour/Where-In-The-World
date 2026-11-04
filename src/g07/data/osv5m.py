"""
OSV-5M

Reading the dataset from the Hugging Face Hub (or local copies) and serving images to PyTorch.
Only what is needed is read from the Hub: the index of an image zip, single images, the CSV rows.
Zips or CSVs already in input/osv5m/ are read locally instead.
"""

import io
import os
import zipfile
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import InterpolationMode, v2

import g07.constants as C
from g07.utils import n_cpus

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
from huggingface_hub import HfFileSystem, hf_hub_download  # noqa: E402

# Reading from the Hub (or local copies)


def read_metadata(path, **kwargs):
    return pd.read_csv(path, dtype={"id": str, "creator_id": str}, **kwargs)


def download_metadata(split):
    """Full <split>.csv into input/osv5m/ (test.csv 116 MB, train.csv 2.9 GB)."""
    return hf_hub_download(
        repo_id=C.HF_REPO_ID, filename=f"{split}.csv", repo_type="dataset", local_dir=C.OSV5M
    )


def download_images(split, shard):
    """Full image shard (~2.5 GB)."""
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


_ZIPS = {}


def read_image(rel_path):
    """Open an image given as 'images/..jpg' (a normal file) or as
    'images/test/00.zip::00/123.jpg' (a member of a zip, read without extracting).
    Every process opens its own ZipFile, because DataLoader workers must not share a file handle."""
    if "::" not in rel_path:
        return Image.open(C.OSV5M / rel_path)
    zip_rel, member = rel_path.split("::")
    key = (os.getpid(), zip_rel)
    if key not in _ZIPS:
        _ZIPS[key] = zipfile.ZipFile(C.OSV5M / zip_rel)
    return Image.open(io.BytesIO(_ZIPS[key].read(member)))


def load_splits():
    """The fixed splits (output/embeddings/splits.parquet). image_path is set for test images only
    ('images/test/NN.zip::member')."""
    return pd.read_parquet(C.SHARD_SPLITS_PATH)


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
