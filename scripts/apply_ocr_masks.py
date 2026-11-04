"""Generate reproducible metatext crops and scene-text masking controls."""

import argparse
from collections import Counter
import json
from pathlib import Path

import pandas as pd
from PIL import Image
from tqdm import tqdm

import g07.constants as C
from g07.masking import crop_and_mask_variants
from g07.masking import load_ocr_detections
from g07.masking import load_rgb_image
from g07.masking import stable_seed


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
    parser.add_argument("--text-only", action="store_true")
    parser.add_argument("--only-text-images", action="store_true")
    parser.add_argument("--expected-images", type=int, default=None)
    args = parser.parse_args()

    source_dir = C.OUTPUT_DIR / args.output_name / args.split
    destination = args.output_dir or (C.OUTPUT_DIR / "masked" / args.output_name / args.split)
    frame = pd.read_parquet(source_dir / "splits.parquet")
    detections = load_ocr_detections(source_dir / "ocr_text.json")
    if "id" not in frame or "image_path" not in frame:
        raise ValueError("splits.parquet requires id and image_path columns")
    if frame["id"].astype(str).duplicated().any():
        raise ValueError("duplicate image IDs in splits.parquet")

    # Step 1: Select existing OCR-positive images without resampling.
    if args.only_text_images:
        text_ids = {
            image_id
            for image_id, image_detections in detections.items()
            if image_detections
        }
        frame = frame.loc[frame["id"].astype(str).isin(text_ids)].copy()
        print(f"Selected {len(frame)} existing text images", flush=True)

    if args.expected_images is not None and len(frame) != args.expected_images:
        raise ValueError(
            f"Expected {args.expected_images} images, found {len(frame)}"
        )

    records = []
    counts = Counter()
    for row in tqdm(frame.itertuples(index=False), total=len(frame), desc="Mask images"):
        image_id = str(row.id)
        if image_id not in detections:
            raise ValueError(f"missing OCR record for image {image_id}")
        image_path = C.OSV5M / str(row.image_path)
        if not image_path.is_file():
            raise FileNotFoundError(
                f"missing source image {image_path}; run --export-images-only first"
            )
        image = load_rgb_image(image_path)
        image_seed = stable_seed(image_id, args.seed)
        try:
            result = crop_and_mask_variants(
                image, detections[image_id], image_seed,
                mask_padding=args.mask_padding,
                crop_margin=args.crop_margin,
                edge_fraction=args.edge_fraction,
                refine_labels=not args.no_refine_labels,
                horizontal_gap_fraction=args.horizontal_gap_fraction,
                vertical_gap_fraction=args.vertical_gap_fraction,
                generate_random=not args.text_only,
            )
        except ValueError as exc:
            # Step 2: Identify the failing image and preserve OCR diagnostics.
            error_details = {
                "image_id": image_id,
                "image_path": str(image_path),
                "image_width": int(image.shape[1]),
                "image_height": int(image.shape[0]),
                "original_detections": detections[image_id],
                "crop_margin": args.crop_margin,
                "edge_fraction": args.edge_fraction,
                "refine_labels": not args.no_refine_labels,
                "horizontal_gap_fraction": args.horizontal_gap_fraction,
                "vertical_gap_fraction": args.vertical_gap_fraction,
                "error": str(exc),
            }
            destination.mkdir(parents=True, exist_ok=True)
            error_path = destination / "masking_error.json"
            error_path.write_text(
                json.dumps(error_details, indent=2), encoding="utf-8"
            )
            raise ValueError(
                f"Masking failed for image_id={image_id}, "
                f"path={image_path}, "
                f"dimensions={image.shape[1]}x{image.shape[0]}. "
                f"Diagnostics: {error_path}. Original error: {exc}"
            ) from exc
        paths = {}
        # Original images remain in their existing source directory.
        conditions = ("text_removed",) if args.text_only else (
            "text_removed", "random_masked"
        )
        for condition in conditions:
            target = destination / condition / f"{image_id}.jpg"
            save_variant(result[condition], target)
            paths[f"{condition}_path"] = str(target)

        refined = result["refined_detections"]
        has_metatext = any(d.get("is_metatext", False) for d in refined)
        has_scene_text = any(not d.get("is_metatext", False) for d in refined)
        if has_metatext and has_scene_text:
            category = "both"
        elif has_metatext:
            category = "metatext_only"
        elif has_scene_text:
            category = "scene_text_only"
        else:
            category = "no_text"
        counts[category] += 1
        if result["top_pixels"] or result["bottom_pixels"]:
            counts["cropped_images"] += 1
        if result["text_mask_pixels"]:
            counts["box_masked_images"] += 1

        records.append({
            "refined_category": category,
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
            "random_seed": image_seed,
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
            "only_text_images": args.only_text_images,
            "seed": args.seed,
            "mask_padding": args.mask_padding,
            "crop_margin": args.crop_margin,
            "edge_fraction": args.edge_fraction,
            "refine_labels": not args.no_refine_labels,
            "refinement_rule": "image_level_nearby_meta_scene_all_meta_else_all_scene",
            "horizontal_gap_fraction": args.horizontal_gap_fraction,
            "vertical_gap_fraction": args.vertical_gap_fraction,
            "conditions": (
                ["original", "text_removed"] if args.text_only
                else ["original", "text_removed", "random_masked"]
            ),
            "control_note": (
                "Random controls were not generated."
                if args.text_only else
                "Random rectangular masks share the metatext crop; "
                "exclude records with random_mask_complete=false from "
                "paired random-control evaluations"
            ),
        }, indent=2), encoding="utf-8"
    )
    summary = {
        "total_images": len(records),
        "refined_categories": {
            category: counts[category]
            for category in (
                "metatext_only", "scene_text_only", "no_text", "both"
            )
        },
        "images_with_metatext_tags": (
            counts["metatext_only"] + counts["both"]
        ),
        "cropped_images": counts["cropped_images"],
        "box_masked_images": counts["box_masked_images"],
        "random_controls_generated": not args.text_only,
    }
    (destination / "masking_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Saved {len(records)} masked images under {destination}")


if __name__ == "__main__":
    main()
