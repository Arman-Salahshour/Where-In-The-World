"""Embed OCR sample originals and masking variants using the frozen GeoCLIP encoder.

Test: four unique embedding banks support five experiment conditions.
Train: original and text-removed banks support original versus masked training.

Each bank is written in restartable NPZ chunks; unchanged images are embedded once.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

import g07.constants as C
from g07.data.encoder import load_geo_encoder
from g07.data.osv5m import image_transforms, read_image

TEST_CONDITIONS = {
    "experiment_1_original": "experiment_1_original_path",
    "experiment_2_metadata_removed": "experiment_2_metadata_removed_path",
    "experiment_3_all_text_removed": "experiment_3_all_text_removed_path",
    "experiment_4_random_metadata": "experiment_4_random_metadata_path",
    "experiment_5_random_all_text": "experiment_5_random_all_text_path",
}
BANKS = ("original", "masked_images", "random_mask_metadata", "random_mask_all_text")


def resolve_image_path(path):
    """
    Input:
        path: Absolute or project-relative image path, or OSV-5M ZIP reference.
    Output:
        resolved: Path or ZIP reference suitable for the image loader.
    """
    path = str(path)
    if "::" in path:
        return path
    candidate = Path(path)
    if candidate.is_absolute() or candidate.exists():
        return str(candidate)
    return str(C.OSV5M / candidate)


def load_rows(split, source_dir, mask_dir):
    """
    Input:
        split: Either 'test' or 'train'.
        source_dir: Existing OCR sampling output with splits.parquet.
        mask_dir: Directory containing the masking manifest.
    Output:
        assignments: One row per OCR-selected image and experiment-bank selection.
        bank_paths: Unique image IDs and file paths per embedding bank.
    """
    frame = pd.read_parquet(source_dir / "splits.parquet")
    if not {"id", "image_path"}.issubset(frame.columns):
        raise ValueError("OCR splits.parquet requires id and image_path columns")
    frame = frame.copy()
    frame["id"] = frame["id"].astype(str)
    if frame["id"].duplicated().any():
        raise ValueError("Duplicate image IDs in OCR splits.parquet")

    with (mask_dir / "manifest.json").open(encoding="utf-8") as file:
        mask_records = json.load(file)
    by_id = {str(record["id"]): record for record in mask_records}
    if len(by_id) != len(mask_records):
        raise ValueError("Duplicate image IDs in masking manifest")

    bank_paths = {name: {} for name in BANKS}
    assignment_rows = []
    for row in frame.itertuples(index=False):
        image_id = row.id
        source_path = resolve_image_path(C.OSV5M / str(row.image_path))
        record = by_id.get(image_id)
        bank_paths["original"][image_id] = source_path
        assignment = {"id": image_id}

        if split == "test":
            if record is None:
                raise ValueError(f"Missing test manifest record for {image_id}")
            for condition, field in TEST_CONDITIONS.items():
                selected_path = record.get(field)
                if not selected_path:
                    raise ValueError(f"Missing {field} for {image_id}")
                selected_path = resolve_image_path(selected_path)
                if selected_path == source_path:
                    assignment[condition] = "original"
                    continue
                matching_bank = None
                for bank in BANKS[1:]:
                    if Path(selected_path).parent.name == bank:
                        matching_bank = bank
                        break
                if matching_bank is None:
                    raise ValueError(
                        f"Unrecognized experiment path for {image_id}, {field}: {selected_path}"
                    )
                bank_paths[matching_bank][image_id] = selected_path
                assignment[condition] = matching_bank
        else:
            assignment["original"] = "original"
            assignment["all_text_removed"] = "original"
            if record is not None:
                transformed = record.get("text_removed_path")
                if not transformed:
                    raise ValueError(f"Missing text_removed_path for {image_id}")
                bank_paths["masked_images"][image_id] = resolve_image_path(transformed)
                assignment["all_text_removed"] = "masked_images"

        assignment_rows.append(assignment)

    if split == "train":
        unknown_ids = set(by_id) - set(frame["id"])
        if unknown_ids:
            raise ValueError(
                f"Training manifest IDs not in sample: {list(sorted(unknown_ids))[:3]}"
            )
    elif set(by_id) != set(frame["id"]):
        raise ValueError("Test manifest and OCR split image IDs differ")

    return pd.DataFrame(assignment_rows), bank_paths


class ImagePathDataset(Dataset):
    """Load normal image files or OSV-5M ZIP-member references."""

    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        image_id, path = self.items[index]
        try:
            if "::" in path:
                with read_image(path) as image:
                    pixels = image_transforms(image.convert("RGB"))
            else:
                with Image.open(path) as image:
                    pixels = image_transforms(image.convert("RGB"))
        except (OSError, FileNotFoundError) as exc:
            raise FileNotFoundError(
                f"Cannot read image_id={image_id} at {path}. "
                "Export the missing OCR-sample originals before embedding."
            ) from exc
        return pixels, image_id


def save_chunk(path, ids, embeddings):
    """
    Input:
        path: Final NPZ output path.
        ids: IDs represented by this chunk.
        embeddings: Float16 image embedding matrix.
    Output:
        result: Atomically saved NPZ file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as file:
        np.savez(file, ids=np.asarray(ids, dtype=str), embeddings=embeddings)
    temporary.replace(path)


def embed_bank(encoder, name, paths, destination, batch_size, chunk_size, workers):
    """
    Input:
        encoder: Frozen GeoCLIP image encoder.
        name: Bank label (original, masked_images or random control).
        paths: Dictionary mapping IDs to image paths.
        destination: Output embedding directory.
        batch_size: Images per forward pass.
        chunk_size: Image count in each restartable NPZ chunk.
        workers: DataLoader worker process count.
    Output:
        count: Number of embeddings available in this bank.
    """
    items = sorted(paths.items())
    if not items:
        return 0
    device = next(encoder.parameters()).device
    bank_dir = destination / name
    for offset in tqdm(range(0, len(items), chunk_size), desc=f"Embed {name}"):
        chunk = items[offset : offset + chunk_size]
        target = bank_dir / f"{offset // chunk_size:05d}.npz"
        expected_ids = [image_id for image_id, _ in chunk]
        if target.exists():
            with np.load(target) as existing:
                existing_ids = existing["ids"].tolist()
                shape = existing["embeddings"].shape
            if existing_ids != expected_ids or shape[0] != len(chunk):
                raise ValueError(f"Stale embedding chunk (IDs or shape differ): {target}")
            continue
        loader = DataLoader(
            ImagePathDataset(chunk),
            batch_size=batch_size,
            shuffle=False,
            num_workers=workers,
            pin_memory=device.type == "cuda",
        )
        batches = []
        seen_ids = []
        with torch.inference_mode():
            for images, ids in loader:
                result = encoder(images.to(device, non_blocking=True))
                batches.append(result.detach().cpu().numpy().astype(np.float16))
                seen_ids.extend(ids)
        if seen_ids != expected_ids:
            raise ValueError(f"Dataloader ID ordering mismatch for {name} chunk")
        save_chunk(target, seen_ids, np.concatenate(batches))
    return len(items)


def load_condition_embeddings(destination, condition):
    """
    Input:
        destination: Directory containing assignments.parquet and embedding banks.
        condition: Experiment column in assignments.parquet.
    Output:
        ids: Image IDs in the original OCR sample order.
        embeddings: Float32 embedding matrix with one row per selected image.
    """
    assignments = pd.read_parquet(destination / "assignments.parquet")
    if condition not in assignments:
        raise ValueError(f"Unknown condition {condition!r}")
    ids = assignments["id"].astype(str).tolist()
    positions = {image_id: index for index, image_id in enumerate(ids)}
    output = None
    found = np.zeros(len(ids), dtype=bool)
    for bank in assignments[condition].unique():
        expected = set(assignments.loc[assignments[condition] == bank, "id"].astype(str))
        for file in sorted((destination / bank).glob("*.npz")):
            with np.load(file) as chunk:
                chunk_ids = chunk["ids"].tolist()
                vectors = chunk["embeddings"]
                if output is None:
                    output = np.empty((len(ids), vectors.shape[1]), dtype=np.float32)
                for image_id, vector in zip(chunk_ids, vectors, strict=False):
                    if image_id in expected:
                        index = positions[image_id]
                        if found[index]:
                            raise ValueError(f"Duplicate embedding for {image_id}")
                        output[index] = vector
                        found[index] = True
    if not found.all():
        raise FileNotFoundError(f"Missing {int((~found).sum())} embeddings for {condition}")
    return ids, output


def main():
    """
    Input:
        None: CLI arguments naming the OCR sample and masking directory.
    Output:
        result: Restartable embedding chunks and five-condition index for test.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "test"), required=True)
    parser.add_argument("--output-name", required=True)
    parser.add_argument("--mask-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=C.BATCH_SIZE)
    parser.add_argument("--chunk-size", type=int, default=2048)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if min(args.batch_size, args.chunk_size) < 1 or args.workers < 0:
        parser.error("batch-size and chunk-size must be positive; workers nonnegative")
    source_dir = C.OUTPUT_DIR / args.output_name / args.split
    assignments, banks = load_rows(args.split, source_dir, args.mask_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    assignment_path = args.output_dir / "assignments.parquet"
    if assignment_path.exists():
        old = pd.read_parquet(assignment_path)
        if not old.equals(assignments):
            raise ValueError("Assignments changed: use a new output directory")
    else:
        assignments.to_parquet(assignment_path, index=False)

    # Step 1: Reject accidental reuse of chunks for different source paths.
    fingerprints = {
        name: hashlib.sha256(
            json.dumps(sorted(paths.items()), separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        for name, paths in banks.items()
    }
    fingerprint_path = args.output_dir / "source_fingerprints.json"
    if fingerprint_path.exists():
        stored = json.loads(fingerprint_path.read_text(encoding="utf-8"))
        if stored != fingerprints:
            raise ValueError("Embedding inputs changed: use a new output directory")
    else:
        existing_chunks = list(args.output_dir.glob("*/*.npz"))
        if existing_chunks:
            raise ValueError("Embedding chunks exist without source fingerprints")
        fingerprint_path.write_text(json.dumps(fingerprints, indent=2), encoding="utf-8")

    encoder = load_geo_encoder()
    encoder.eval()
    counts = {}
    for name in BANKS:
        if args.split == "train" and name.startswith("random_mask_"):
            continue
        counts[name] = embed_bank(
            encoder,
            name,
            banks[name],
            args.output_dir,
            args.batch_size,
            args.chunk_size,
            args.workers,
        )
    summary = {
        "split": args.split,
        "source": str(source_dir),
        "mask_dir": str(args.mask_dir),
        "image_count": len(assignments),
        "bank_counts": counts,
        "conditions": [column for column in assignments if column != "id"],
        "encoder": "GeoCLIP frozen image tower; OSV5M 224px preprocessing",
        "embedding_dtype": "float16",
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
