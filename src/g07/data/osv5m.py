"""
OSV-5M

Reading the dataset from the Hugging Face Hub (or local copies) and serving
images to PyTorch.

Only what is needed is read from the Hub: the index of an image zip,
single images, and CSV rows.

Zips or CSVs already in input/osv5m/ are read locally instead.
"""

import hashlib
import io
import os
import zipfile
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import InterpolationMode, v2
from tqdm import tqdm

import g07.constants as C
from g07.utils import n_cpus

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from huggingface_hub import (
    HfFileSystem,  # noqa: E402
    hf_hub_download,  # noqa: E402
)

# Step 1: Read metadata and image shards


def read_metadata(path, **kwargs):
    """
    Input:
        path: CSV file path or file-like object.
        kwargs: Additional arguments passed to pandas.read_csv.
    Output:
        dataframe: DataFrame containing dataset metadata.
    """
    return pd.read_csv(
        path,
        dtype={"id": str, "creator_id": str},
        **kwargs,
    )


def download_metadata(split):
    """
    Input:
        split: Dataset split name.
    Output:
        path: Local path to the downloaded metadata CSV.
    """
    return hf_hub_download(
        repo_id=C.HF_REPO_ID,
        filename=f"{split}.csv",
        repo_type="dataset",
        local_dir=C.OSV5M,
    )


def download_images(split, shard):
    """
    Input:
        split: Dataset split name.
        shard: Image shard identifier.
    Output:
        path: Local path to the downloaded image ZIP.
    """
    return hf_hub_download(
        repo_id=C.HF_REPO_ID,
        filename=f"images/{split}/{shard}.zip",
        repo_type="dataset",
        local_dir=C.OSV5M,
    )


def open_file(rel_path, block_size=2**20):
    """
    Input:
        rel_path: File path relative to the OSV-5M dataset root.
        block_size: Remote filesystem read block size.
    Output:
        file: Open binary file handle.
    """
    local_path = C.OSV5M / rel_path

    if local_path.exists():
        return open(local_path, "rb")  # noqa: SIM115

    return HfFileSystem().open(
        f"{C.HF_ROOT}/{rel_path}",
        "rb",
        block_size=block_size,
    )


def list_shard(split, shard):
    """
    Input:
        split: Dataset split name.
        shard: Image shard identifier.
    Output:
        zip_file: Open ZIP archive.
        members: Mapping from image IDs to ZIP member paths.
    """
    zip_file = zipfile.ZipFile(
        open_file(
            f"images/{split}/{shard}.zip",
            block_size=2**18,
        )
    )

    members = {Path(name).stem: name for name in zip_file.namelist() if name.endswith(".jpg")}

    return zip_file, members


# Step 2: Retrieve and cache OCR sampling metadata


def metadata_rows(split, ids, shards):
    """
    Input:
        split: Dataset split name.
        ids: Image IDs to retrieve metadata for.
        shards: Image shard identifiers used for the cache filename.
    Output:
        dataframe: DataFrame containing the requested metadata rows.
    """
    ids = {str(image_id) for image_id in ids}

    shard_label = "-".join(shards)
    cache_name = f"{split}_shards_{shard_label}.csv"

    if len(cache_name.encode("utf-8")) > 240:
        shard_hash = hashlib.sha256(shard_label.encode("utf-8")).hexdigest()[:16]

        cache_name = f"{split}_shards_sha256_{shard_hash}.csv"

    cache_path = C.OSV5M / cache_name

    if cache_path.exists():
        return read_metadata(cache_path)

    found = set()
    rows = []

    with open_file(f"{split}.csv", block_size=2**24) as file:
        chunks = read_metadata(
            file,
            chunksize=100_000,
        )

        for chunk in tqdm(
            chunks,
            desc=f"{split}.csv",
            unit="chunk",
        ):
            selected = chunk[chunk["id"].isin(ids)]

            if not selected.empty:
                rows.append(selected)
                found.update(selected["id"])

            if found == ids:
                break

    dataframe = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()

    dataframe.to_csv(cache_path, index=False)

    return dataframe


# Step 3: Load local images and ZIP members

_ZIPS = {}


def read_image(rel_path):
    """
    Input:
        rel_path: Relative image path or ZIP member reference.
    Output:
        image: PIL image loaded from disk or a ZIP archive.
    """
    rel_path = str(rel_path)

    if "::" not in rel_path:
        return Image.open(C.OSV5M / rel_path)

    zip_rel, member = rel_path.split("::", maxsplit=1)
    key = (os.getpid(), zip_rel)

    if key not in _ZIPS:
        _ZIPS[key] = zipfile.ZipFile(C.OSV5M / zip_rel)

    image_bytes = _ZIPS[key].read(member)

    return Image.open(io.BytesIO(image_bytes))


def load_splits():
    """
    Input:
        None: Uses the configured dataset split path.
    Output:
        dataframe: DataFrame containing the fixed dataset splits.
    """
    return pd.read_parquet(C.SHARD_SPLITS_PATH)


def image_by_id(image_id, split="test"):
    """
    Input:
        image_id: Image ID as in the metadata.
        split: Dataset split to search.
    Output:
        image: RGB PIL image from the first local ZIP shard that contains the ID.
    """
    for path in sorted((C.OSV5M / "images" / split).glob("*.zip")):
        zip_file, members = list_shard(split, path.stem)
        with zip_file:
            if str(image_id) in members:
                image_bytes = zip_file.read(members[str(image_id)])
                return Image.open(io.BytesIO(image_bytes)).convert("RGB")

    raise FileNotFoundError(f"image {image_id} is not in the local {split} ZIP files")


# Step 4: Define image preprocessing

# Geometry only: 224x224 RGB in [0, 1].
# CLIP normalization happens inside GeoEncoder.
image_transforms = v2.Compose(
    [
        v2.Resize(
            224,
            interpolation=InterpolationMode.BICUBIC,
            antialias=True,
        ),
        v2.CenterCrop(224),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
    ]
)


def load_image(path):
    """
    Input:
        path: Local image path.
    Output:
        image: Preprocessed PyTorch image tensor.
    """
    with Image.open(path) as image:
        return image_transforms(image.convert("RGB"))


# Step 5: Define the PyTorch dataset and loader


class OSVDataset(Dataset):
    """PyTorch dataset yielding preprocessed images and image IDs."""

    def __init__(self, splits, split):
        """
        Input:
            splits: DataFrame containing dataset split assignments.
            split: Dataset split to select.
        Output:
            result: Initialized dataset.
        """
        self.df = splits[splits["split"] == split]

    def __len__(self):
        """
        Input:
            None: Uses the selected dataset split.
        Output:
            length: Number of images in the dataset.
        """
        return len(self.df)

    def __getitem__(self, key):
        """
        Input:
            key: Index of the image to retrieve.
        Output:
            result: Tuple containing an image tensor and image ID.
        """
        row = self.df.iloc[key]

        with read_image(row["image_path"]) as image:
            tensor = image_transforms(image.convert("RGB"))

        return tensor, row["id"]


def make_loader(
    splits,
    split,
    batch_size=C.BATCH_SIZE,
    shuffle=False,
    num_workers=None,
):
    """
    Input:
        splits: DataFrame containing dataset split assignments.
        split: Dataset split to load.
        batch_size: Number of images per batch.
        shuffle: Whether to shuffle the dataset.
        num_workers: Number of DataLoader worker processes.
    Output:
        loader: Configured PyTorch DataLoader.
    """
    return DataLoader(
        OSVDataset(splits, split),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=n_cpus() if num_workers is None else num_workers,
        pin_memory=torch.cuda.is_available(),
    )
