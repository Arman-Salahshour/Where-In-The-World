"""Generate reproducible metatext crops and scene-text masking controls."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

import g07.constants as C
from g07.masking import crop_and_mask_variants


def stable_seed(image_id, seed):
    """
    Input:
        image_id: Stable image identifier.
        seed: User-provided global seed.
    Output:
        value: Stable image-specific integer seed.
    """
    payload = f"{seed}:{image_id}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def load_ocr_detections(path):
    """
    Input:
        path: Path to ocr_text.json produced by make_ocr_sample.py.
    Output:
        records: Mapping of image IDs to classified OCR detections.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    results = {}
    for item in data:
        image_id = str(item["image_id"])
        if image_id in results:
            raise ValueError(f"duplicate OCR detections for {image_id}")
        detections = item["detections"]
        for detection in detections:
            if "xyxy" not in detection:
                raise ValueError(f"missing OCR coordinates for {image_id}")
            if "is_metatext" not in detection:
                raise ValueError(f"missing metatext classification for {image_id}")
        results[image_id] = detections
    return results


def save_variant(image, target):
    """
    Input:
        image: RGB NumPy pixel array.
        target: Destination JPEG path.
    Output:
        result: None; saves one image, preserving originals.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".tmp")
    try:
        Image.fromarray(image).save(temporary, format="JPEG", quality=95)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    """
    Input:
        None: Reads CLI arguments and OCR sample artifacts.
    Output:
        result: Saves image variants and their geometry manifest.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-name", required=True)
    parser.add_argument("--split", choices=("train", "test", "val"), required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mask-padding", type=int, default=3)
    parser.add_argument("--crop-margin", type=float, default=0.03)
    parser.add_argument("--edge-fraction", type=float, default=0.15)
    parser.add_argument("--horizontal-gap-fraction", type=float, default=0.12)
    parser.add_argument("--vertical-gap-fraction", type=float, default=0.06)
    parser.add_argument("--no-refine-labels", action="store_true")
    args = parser.parse_args()

    source_dir = C.OUTPUT_DIR / args.output_name / args.split
    destination = args.output_dir or (C.OUTPUT_DIR / "masked" / args.output_name / args.split)
    frame = pd.read_parquet(source_dir / "splits.parquet")
    detections = load_ocr_detections(source_dir / "ocr_text.json")
    if "id" not in frame or "image_path" not in frame:
        raise ValueError("splits.parquet requires id and image_path columns")
    if frame["id"].astype(str).duplicated().any():
        raise ValueError("duplicate image IDs in splits.parquet")

    records = []
    for row in tqdm(frame.itertuples(index=False), total=len(frame), desc="Mask images"):
        image_id = str(row.id)
        if image_id not in detections:
            raise ValueError(f"missing OCR record for image {image_id}")
        image_path = C.OSV5M / str(row.image_path)
        if not image_path.is_file():
            raise FileNotFoundError(
                f"missing source image {image_path}; run --export-images-only first"
            )
        with Image.open(image_path) as opened:
            image = np.asarray(opened.convert("RGB"))
        result = crop_and_mask_variants(
            image, detections[image_id], stable_seed(image_id, args.seed),
            mask_padding=args.mask_padding,
            crop_margin=args.crop_margin,
            edge_fraction=args.edge_fraction,
            refine_labels=not args.no_refine_labels,
            horizontal_gap_fraction=args.horizontal_gap_fraction,
            vertical_gap_fraction=args.vertical_gap_fraction,
        )
        paths = {}
        # Original images remain in their existing source directory.
        for condition in ("text_removed", "random_masked"):
            target = destination / condition / f"{image_id}.jpg"
            save_variant(result[condition], target)
            paths[f"{condition}_path"] = str(target)
        records.append({
            "id": image_id,
            "original_path": str(image_path),
            **paths,
            "crop_xyxy": result["crop_xyxy"],
            "top_crop_pixels": result["top_pixels"],
            "bottom_crop_pixels": result["bottom_pixels"],
            "scene_mask_boxes_xyxy": result["mask_xyxy"],
            "text_mask_pixels": result["text_mask_pixels"],
            "random_mask_pixels": result["random_mask_pixels"],
            "random_mask_complete": result["random_mask_complete"],
            "random_mask_boxes_xyxy": result["random_mask_boxes_xyxy"],
            "random_seed": stable_seed(image_id, args.seed),
            "remaining_metatext_count": result["remaining_metatext_count"],
            "refined_detections": result["refined_detections"],
            "label_changes": result["label_changes"],
        })

    destination.mkdir(parents=True, exist_ok=True)
    (destination / "manifest.json").write_text(
        json.dumps(records, indent=2), encoding="utf-8"
    )
    (destination / "config.json").write_text(
        json.dumps({
            "source": str(source_dir),
            "seed": args.seed,
            "mask_padding": args.mask_padding,
            "crop_margin": args.crop_margin,
            "edge_fraction": args.edge_fraction,
            "refine_labels": not args.no_refine_labels,
            "refinement_rule": "image_level_nearby_meta_scene_all_meta_else_all_scene",
            "horizontal_gap_fraction": args.horizontal_gap_fraction,
            "vertical_gap_fraction": args.vertical_gap_fraction,
            "conditions": ["original", "text_removed", "random_masked"],
            "control_note": (
                "random rectangular masks share the metatext crop; "
                "exclude records with random_mask_complete=false from "
                "paired random-control evaluations"
            ),
        }, indent=2), encoding="utf-8"
    )
    print(f"Saved {len(records)} masked image pairs under {destination}")


if __name__ == "__main__":
    main()
