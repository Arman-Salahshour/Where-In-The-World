"""Generate reproducible metatext crops and scene-text masking controls."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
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


def apply_random_boxes(image, boxes):
    """
    Input:
        image: RGB image after applying its random crop.
        boxes: Randomized box coordinates in the cropped image.
    Output:
        variant: Image with the randomized rectangles blacked out.
    """
    variant = image.copy()
    height, width = variant.shape[:2]
    for left, top, right, bottom in boxes:
        left = max(0, min(width, int(left)))
        right = max(0, min(width, int(right)))
        top = max(0, min(height, int(top)))
        bottom = max(0, min(height, int(bottom)))
        variant[top:bottom, left:right] = 0
    return variant


def overlaps_ocr(boxes, detections):
    """
    Input:
        boxes: Rectangles in recipient image coordinates.
        detections: OCR detections on the recipient image.
    Output:
        overlaps: Whether any randomized rectangle intersects OCR text.
    """
    return any(
        x0 < original["xyxy"][2]
        and x1 > original["xyxy"][0]
        and y0 < original["xyxy"][3]
        and y1 > original["xyxy"][1]
        for x0, y0, x1, y1 in boxes
        for original in detections
    )


def random_crop_from_donor(image, donor, detections, seed):
    """
    Input:
        image: Recipient RGB image.
        donor: Actual metadata crop geometry and donor image dimensions.
        detections: OCR boxes on the recipient image.
        seed: Reproducible random seed.
    Output:
        variant: Recipient with a random crop of matched relative height.
        crop_xyxy: Applied recipient crop coordinates.
        overlap_fallback: Whether the selected crop removes recipient OCR text.
    """
    height, width = image.shape[:2]
    donor_height = donor["height"]
    donor_crop = donor["crop_xyxy"]
    retained_fraction = (donor_crop[3] - donor_crop[1]) / donor_height
    if height < 2 or not 0 < retained_fraction < 1:
        raise ValueError("random crop cannot remove positive image area")
    keep_height = max(1, min(height - 1, round(height * retained_fraction)))

    possible_tops = np.arange(height - keep_height + 1)
    # Step 1: Prefer crops retaining all original recipient OCR boxes.
    scores = np.zeros(len(possible_tops), dtype=np.float64)
    total_text_area = 0.0
    for detection in detections:
        left, top, right, bottom = detection["xyxy"]
        box_width = max(0.0, min(width, right) - max(0.0, left))
        box_height = max(0.0, min(height, bottom) - max(0.0, top))
        total_text_area += box_width * box_height
        scores += box_width * np.maximum(
            0.0,
            np.minimum(bottom, possible_tops + keep_height)
            - np.maximum(top, possible_tops),
        )
    options = possible_tops[scores == scores.max()]
    rng = np.random.default_rng(seed)
    top = int(rng.choice(options))
    bottom = top + keep_height
    overlap_fallback = bool(
        total_text_area - float(scores[top]) > 1e-6
    )
    return image[top:bottom].copy(), [0, top, width, bottom], overlap_fallback


def random_boxes_from_donor(image, donor, detections, seed, attempts=100):
    """
    Input:
        image: Recipient RGB image.
        donor: Actual scene-text boxes and donor image dimensions.
        detections: Recipient OCR boxes to avoid when feasible.
        seed: Reproducible random seed.
        attempts: Maximum OCR-free random placement attempts.
    Output:
        variant: Recipient with matched black rectangles.
        boxes: Applied rectangular coordinates in recipient dimensions.
        overlap_fallback: Whether an OCR-overlapping placement was accepted.
    """
    height, width = image.shape[:2]
    donor_width = donor["width"]
    donor_height = donor["height"]
    donor_boxes = donor["scene_mask_boxes_xyxy"]
    if not donor_boxes:
        raise ValueError("box donor has no scene-text rectangles")
    if not width or not height or not donor_width or not donor_height:
        raise ValueError("invalid source or recipient dimensions")

    # Step 2: Preserve donor rectangle sizes and relative group layout.
    scaled_boxes = [
        [
            round(x0 * width / donor_width),
            round(y0 * height / donor_height),
            round(x1 * width / donor_width),
            round(y1 * height / donor_height),
        ]
        for x0, y0, x1, y1 in donor_boxes
    ]
    min_x = min(box[0] for box in scaled_boxes)
    min_y = min(box[1] for box in scaled_boxes)
    max_x = max(box[2] for box in scaled_boxes)
    max_y = max(box[3] for box in scaled_boxes)
    group_width = max_x - min_x
    group_height = max_y - min_y
    if group_width > width or group_height > height:
        raise ValueError("donor mask group cannot fit on recipient")

    rng = np.random.default_rng(seed)

    def sample_boxes():
        offset_x = int(rng.integers(-min_x, width - max_x + 1))
        offset_y = int(rng.integers(-min_y, height - max_y + 1))
        return [
            [x0 + offset_x, y0 + offset_y, x1 + offset_x, y1 + offset_y]
            for x0, y0, x1, y1 in scaled_boxes
        ]

    # Step 3: Try to avoid OCR text, then accept overlap if necessary.
    for _ in range(attempts):
        boxes = sample_boxes()
        if not overlaps_ocr(boxes, detections):
            return apply_random_boxes(image, boxes), boxes, False

    boxes = sample_boxes()
    return apply_random_boxes(image, boxes), boxes, overlaps_ocr(
        boxes, detections
    )


def create_random_control(frame, annotations, donors, destination, condition, seed):
    """
    Input:
        frame: Complete 18K test manifest.
        annotations: OCR detections keyed by image ID.
        donors: Actual transformed text-image geometry records.
        destination: Experiment output directory.
        condition: Random control directory name.
        seed: Global random seed.
    Output:
        assignments: Recipient image ID to random transformation metadata.
    """
    rng = np.random.default_rng(seed)
    rows = list(frame.itertuples(index=False))
    rng.shuffle(rows)
    shuffled_donors = donors.copy()
    rng.shuffle(shuffled_donors)
    assignments = {}

    for donor in tqdm(shuffled_donors, desc=condition):
        # Step 4: Retry different recipients only when geometry cannot fit.
        for row in rows:
            image_id = str(row.id)
            if image_id in assignments or image_id == donor["id"]:
                continue
            path = C.OSV5M / str(row.image_path)
            if not path.is_file():
                raise FileNotFoundError(
                    f"missing random-control source image {path}; "
                    "export the full 18K test dataset first"
                )
            image = load_rgb_image(path)
            image_seed = stable_seed(
                f"{condition}:{donor['id']}:{image_id}", seed
            )
            try:
                if donor["operation"] == "crop":
                    variant, geometry, overlap_fallback = random_crop_from_donor(
                        image, donor, annotations.get(image_id, []), image_seed
                    )
                    geometry_key = "crop_xyxy"
                else:
                    variant, geometry, overlap_fallback = random_boxes_from_donor(
                        image, donor, annotations.get(image_id, []), image_seed
                    )
                    geometry_key = "mask_boxes_xyxy"
            except ValueError:
                continue

            target = destination / condition / f"{image_id}.jpg"
            save_variant(variant, target)
            assignments[image_id] = {
                "path": str(target),
                "operation": donor["operation"],
                "donor_image_id": donor["id"],
                "random_seed": image_seed,
                "random_mask_placement": (
                    "fallback_overlap" if overlap_fallback else "ocr_free"
                ),
                "overlaps_recipient_text": overlap_fallback,
                geometry_key: geometry,
            }
            break
        else:
            raise ValueError(
                f"Could only generate {len(assignments)} of {len(donors)} "
                f"requested random treatments for {condition}. "
                f"Unplaceable donor image_id={donor['id']}, "
                f"operation={donor['operation']}, "
                f"geometry={donor['crop_xyxy'] if donor['operation'] == 'crop' else donor['scene_mask_boxes_xyxy']}"
            )
    return assignments


def run_all_experiments(args, frame, annotations, source_dir, destination):
    """
    Input:
        args: Parsed command-line arguments.
        frame: All 18K existing test images.
        annotations: Original OCR detections.
        source_dir: OCR sample directory.
        destination: Experimental output directory.
    Output:
        result: Saves all actual and randomly assigned experimental variants.
    """
    text_rows = frame.loc[
        frame["id"].astype(str).isin(
            image_id for image_id, boxes in annotations.items() if boxes
        )
    ]
    if len(text_rows) != args.expected_images:
        raise ValueError(
            f"Expected {args.expected_images} text images; "
            f"found {len(text_rows)}"
        )

    records = {}
    crop_donors = []
    box_donors = []
    counts = Counter()

    # Step 1: Process only the 2,000 original OCR-positive images.
    for row in tqdm(
        text_rows.itertuples(index=False), total=len(text_rows),
        desc="Actual text removal",
    ):
        image_id = str(row.id)
        image_path = C.OSV5M / str(row.image_path)
        image = load_rgb_image(image_path)
        image_seed = stable_seed(image_id, args.seed)
        try:
            result = crop_and_mask_variants(
                image,
                annotations[image_id],
                image_seed,
                mask_padding=args.mask_padding,
                crop_margin=args.crop_margin,
                edge_fraction=args.edge_fraction,
                refine_labels=not args.no_refine_labels,
                horizontal_gap_fraction=args.horizontal_gap_fraction,
                vertical_gap_fraction=args.vertical_gap_fraction,
                generate_random=False,
            )
        except ValueError as exc:
            destination.mkdir(parents=True, exist_ok=True)
            error_path = destination / "masking_error.json"
            error_path.write_text(json.dumps({
                "image_id": image_id,
                "image_path": str(image_path),
                "image_dimensions": list(image.shape[:2]),
                "detections": annotations[image_id],
                "error": str(exc),
            }, indent=2), encoding="utf-8")
            raise ValueError(
                f"Actual masking failed for {image_id}; "
                f"details at {error_path}: {exc}"
            ) from exc

        refined = result["refined_detections"]
        category = (
            "metatext_only" if all(box["is_metatext"] for box in refined)
            else "scene_text_only"
        )
        has_crop = bool(result["top_pixels"] or result["bottom_pixels"])
        has_mask = bool(result["text_mask_pixels"])
        if has_crop and has_mask:
            raise ValueError(f"image {image_id} has both crop and box masks")
        if not has_crop and not has_mask:
            raise ValueError(f"image {image_id} has no text-removal operation")

        operation = "crop" if has_crop else "boxes"
        target = destination / "masked_images" / f"{image_id}.jpg"
        save_variant(result["text_removed"], target)
        donor = {
            "id": image_id,
            "operation": operation,
            "width": int(image.shape[1]),
            "height": int(image.shape[0]),
            "crop_xyxy": result["crop_xyxy"],
            "scene_mask_boxes_xyxy": result["mask_xyxy"],
        }
        if has_crop:
            crop_donors.append(donor)
        else:
            box_donors.append(donor)
        counts[category] += 1
        records[image_id] = {
            "id": image_id,
            "classification": category,
            "actual_operation": operation,
            "actual_crop_xyxy": result["crop_xyxy"],
            "actual_mask_boxes_xyxy": result["mask_xyxy"],
            "masked_images_path": str(target),
            "refined_detections": refined,
            "label_changes": result["label_changes"],
        }

    # Step 2: Assign metatext-sized random crops across all 18K images.
    random_meta = create_random_control(
        frame, annotations, crop_donors, destination,
        "random_mask_metadata", args.seed + 1,
    )

    # Step 3: Assign equal numbers of random crops and boxes across all 18K.
    random_all = create_random_control(
        frame, annotations, crop_donors + box_donors, destination,
        "random_mask_all_text", args.seed + 2,
    )

    # Step 4: Reference original images when a condition does not transform them.
    manifest = []
    for row in frame.itertuples(index=False):
        image_id = str(row.id)
        original_path = str(C.OSV5M / str(row.image_path))
        record = records.get(image_id, {
            "id": image_id,
            "classification": "no_text",
            "actual_operation": None,
            "masked_images_path": None,
        })
        actual_path = record["masked_images_path"]
        is_meta = record["classification"] == "metatext_only"
        record.update({
            "original_path": original_path,
            "experiment_1_original_path": original_path,
            "experiment_2_metadata_removed_path": (
                actual_path if is_meta else original_path
            ),
            "experiment_3_all_text_removed_path": actual_path or original_path,
            "experiment_4_random_metadata_path": (
                random_meta.get(image_id, {}).get("path", original_path)
            ),
            "experiment_5_random_all_text_path": (
                random_all.get(image_id, {}).get("path", original_path)
            ),
            "random_metadata": random_meta.get(image_id),
            "random_all_text": random_all.get(image_id),
        })
        manifest.append(record)

    destination.mkdir(parents=True, exist_ok=True)
    (destination / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    summary = {
        "total_test_images": len(frame),
        "text_images": len(text_rows),
        "no_text_images": len(frame) - len(text_rows),
        "refined_categories": dict(counts),
        "actual_cropped_images": len(crop_donors),
        "actual_box_masked_images": len(box_donors),
        "experiment_4_random_crops": len(random_meta),
        "experiment_5_random_crops": sum(
            item["operation"] == "crop" for item in random_all.values()
        ),
        "experiment_5_random_masks": sum(
            item["operation"] == "boxes" for item in random_all.values()
        ),
    }
    (destination / "masking_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (destination / "config.json").write_text(
        json.dumps({
            "source": str(source_dir),
            "seed": args.seed,
            "conditions": [
                "original", "metadata_removed", "all_text_removed",
                "random_metadata", "random_all_text",
            ],
            "random_recipient_pool": "all_test_images",
            "random_assignment": "independent uniform shuffles, without replacement per condition",
            "random_crop_geometry": "same retained-height fraction as donor",
            "random_box_geometry": "relative donor rectangles, rigidly relocated",
            "random_boxes_avoid_recipient_ocr": "prefer, fallback to overlap after 100 attempts",
            "random_crops_preserve_recipient_ocr": "prefer, fallback when impossible",
        }, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)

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
    parser.add_argument("--all-experiments", action="store_true")
    parser.add_argument("--only-text-images", action="store_true")
    parser.add_argument("--expected-images", type=int, default=None)
    args = parser.parse_args()
    if args.all_experiments and args.text_only:
        parser.error("--all-experiments and --text-only are mutually exclusive")
    if args.all_experiments and args.only_text_images:
        parser.error("--all-experiments uses all test images; omit --only-text-images")

    source_dir = C.OUTPUT_DIR / args.output_name / args.split
    destination = args.output_dir or (C.OUTPUT_DIR / "masked" / args.output_name / args.split)
    frame = pd.read_parquet(source_dir / "splits.parquet")
    detections = load_ocr_detections(source_dir / "ocr_text.json")
    if "id" not in frame or "image_path" not in frame:
        raise ValueError("splits.parquet requires id and image_path columns")
    if frame["id"].astype(str).duplicated().any():
        raise ValueError("duplicate image IDs in splits.parquet")

    if args.all_experiments:
        if args.expected_images is None:
            parser.error("--all-experiments requires --expected-images for the text subset")
        run_all_experiments(args, frame, detections, source_dir, destination)
        return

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
        # Step 3: Save each actual image once and only applicable controls.
        control_metadata = {}
        if args.all_experiments:
            try:
                variants, control_metadata = all_experiment_variants(
                    image, result, image_id, args.seed
                )
            except ValueError as exc:
                destination.mkdir(parents=True, exist_ok=True)
                error_path = destination / "masking_error.json"
                error_path.write_text(
                    json.dumps({
                        "image_id": image_id,
                        "image_path": str(image_path),
                        "image_width": int(image.shape[1]),
                        "image_height": int(image.shape[0]),
                        "original_detections": detections[image_id],
                        "refined_detections": result["refined_detections"],
                        "crop_xyxy": result["crop_xyxy"],
                        "scene_mask_boxes_xyxy": result["mask_xyxy"],
                        "error": str(exc),
                    }, indent=2), encoding="utf-8"
                )
                raise ValueError(
                    f"Random control failed for image_id={image_id}. "
                    f"Diagnostics: {error_path}. Original error: {exc}"
                ) from exc
        else:
            conditions = ("text_removed",) if args.text_only else (
                "text_removed", "random_masked"
            )
            variants = {condition: result[condition] for condition in conditions}

        paths = {}
        for condition, variant in variants.items():
            target = destination / condition / f"{image_id}.jpg"
            save_variant(variant, target)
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

        if args.all_experiments:
            if not control_metadata["random_controls_complete"]:
                counts["incomplete_random_controls"] += 1
            if control_metadata["random_metadata_applied"]:
                counts["random_metadata_images"] += 1
            if control_metadata["random_all_text_applied"]:
                counts["random_all_text_images"] += 1
            if category == "metatext_only" and not (
                result["top_pixels"] or result["bottom_pixels"]
            ):
                counts["metadata_without_edge_crop"] += 1

        experiment_paths = {}
        if args.all_experiments:
            experiment_paths = {
                "experiment_1_original_path": str(image_path),
                "experiment_2_metadata_removed_path": (
                    paths["masked_images_path"]
                    if category == "metatext_only" else str(image_path)
                ),
                "experiment_3_all_text_removed_path": paths["masked_images_path"],
                "experiment_4_random_metadata_path": (
                    paths.get("random_mask_metadata_path")
                    if category == "metatext_only" else str(image_path)
                ),
                "experiment_5_random_all_text_path": (
                    paths.get("random_mask_all_text_path")
                ),
            }

        records.append({
            "refined_category": category,
            **control_metadata,
            **experiment_paths,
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
                ["original", "metadata_removed", "all_text_removed",
                 "random_metadata", "random_all_text"]
                if args.all_experiments else
                (["original", "text_removed"] if args.text_only
                 else ["original", "text_removed", "random_masked"])
            ),
            "all_experiments": args.all_experiments,
            "experiment_paths": {
                "original": "original_path",
                "metadata_removed": (
                    "masked_images_path for metatext_only, "
                    "otherwise original_path"
                ),
                "all_text_removed": "masked_images_path",
                "random_metadata": (
                    "random_mask_metadata_path if present, "
                    "otherwise original_path"
                ),
                "random_all_text": (
                    "random_mask_all_text_path if present, "
                    "otherwise original_path"
                ),
            } if args.all_experiments else None,
            "control_note": (
                "Random crop and box controls are matched to each "
                "image's actual transformation. Only transformed "
                "variants are saved; other conditions use original_path. "
                "Incomplete random controls have no output path and must "
                "be excluded from paired analyses."
                if args.all_experiments else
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
        "random_metadata_images": counts["random_metadata_images"],
        "random_all_text_images": counts["random_all_text_images"],
        "metadata_without_edge_crop": counts["metadata_without_edge_crop"],
        "incomplete_random_controls": counts["incomplete_random_controls"],
    }
    (destination / "masking_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Saved {len(records)} masked images under {destination}")


if __name__ == "__main__":
    main()
