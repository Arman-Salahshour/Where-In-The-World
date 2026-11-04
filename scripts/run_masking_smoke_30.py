"""Run a 30-image masking smoke test grouped by refined OCR labels."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
from PIL import Image
from PIL import ImageDraw
from PIL import ImageFont
from PIL import ImageOps

import g07.constants as C
from g07.masking import crop_and_mask_variants
from g07.masking import load_ocr_detections
from g07.masking import load_rgb_image
from g07.masking import refine_metatext_labels
from g07.masking import image_dimensions
from g07.masking import load_ocr_annotations


GROUPS = (
    "metatext_only",
    "scene_text_only",
    "no_text",
)


def classify_detections(detections):
    """
    Input:
        detections: OCR detection dictionaries containing is_metatext flags.
    Output:
        category: One of metatext_only, scene_text_only, or no_text.
    """
    has_metatext = any(item["is_metatext"] for item in detections)
    has_scene_text = any(not item["is_metatext"] for item in detections)

    if has_metatext and has_scene_text:
        raise ValueError("Mixed labels remain after image-level refinement")
    if has_metatext:
        return "metatext_only"
    if has_scene_text:
        return "scene_text_only"
    return "no_text"


def select_images(
    source_dir,
    number_per_group,
    horizontal_gap_fraction=0.12,
    vertical_gap_fraction=0.06,
):
    """
    Input:
        source_dir: OCR sample directory with splits.parquet and ocr_text.json.
        number_per_group: Number of downloaded images required per category.
        horizontal_gap_fraction: Horizontal proximity limit relative to width.
        vertical_gap_fraction: Vertical proximity limit relative to height.
    Output:
        selected: Mapping of categories to selected image records.
    """
    frame = pd.read_parquet(source_dir / "splits.parquet")
    annotations_by_id = load_ocr_annotations(source_dir / "ocr_text.json")
    selected = {group: [] for group in GROUPS}
    used_ids = set()

    for row in frame.to_dict("records"):
        image_id = str(row["id"])
        if image_id in used_ids:
            continue
        record = annotations_by_id.get(image_id)
        if record is None:
            continue
        image_path = C.OSV5M / str(row["image_path"])
        if not image_path.is_file():
            continue
        detections = record["detections"]
        has_metatext = any(item["is_metatext"] for item in detections)
        has_scene_text = any(not item["is_metatext"] for item in detections)
        if has_metatext and has_scene_text:
            width, height = image_dimensions(image_path, row, record)
            refined_detections, _ = refine_metatext_labels(
                detections,
                width,
                height,
                horizontal_gap_fraction=horizontal_gap_fraction,
                vertical_gap_fraction=vertical_gap_fraction,
            )
        else:
            refined_detections = detections
        group = classify_detections(refined_detections)
        if len(selected[group]) >= number_per_group:
            continue
        # Preserve original annotations; the masking script refines them itself.
        selected[group].append((row, record))
        used_ids.add(image_id)
        if all(len(items) == number_per_group for items in selected.values()):
            break

    shortages = {
        group: len(items)
        for group, items in selected.items()
        if len(items) < number_per_group
    }
    if shortages:
        counts = ", ".join(
            f"{group}={len(items)}/{number_per_group}"
            for group, items in selected.items()
        )
        raise RuntimeError(
            "Insufficient already-downloaded images for the smoke test: "
            f"{counts}. Download more test images or reduce --per-group."
        )

    return selected


def write_subsets(selected, source_output, split):
    """
    Input:
        selected: Per-group selected metadata rows and OCR annotations.
        source_output: Name of the smoke-test output dataset.
        split: Dataset split name.
    Output:
        result: Writes separate input manifests for all categories.
    """
    for group, items in selected.items():
        destination = C.OUTPUT_DIR / f"{source_output}_{group}" / split
        destination.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([row for row, _ in items]).to_parquet(
            destination / "splits.parquet", index=False
        )
        (destination / "ocr_text.json").write_text(
            json.dumps(
                [record for _, record in items], ensure_ascii=False, indent=2
            ),
            encoding="utf-8",
        )


def generate_comparisons(destination, group):
    """
    Input:
        destination: Directory containing one group's masking outputs.
        group: Category name for contact-sheet headings.
    Output:
        result: Saves per-image triptychs and one group contact sheet.
    """
    records = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
    comparison_dir = destination / "comparisons"
    comparison_dir.mkdir(parents=True, exist_ok=True)

    panel_width = 320
    panel_height = 220
    label_height = 35
    row_height = panel_height + label_height
    labels = ("Original", "Text removed", "Random boxes")
    font = ImageFont.load_default()
    sheet = Image.new(
        "RGB", (panel_width * len(labels), row_height * len(records)), "white"
    )

    for index, record in enumerate(records):
        paths = (
            Path(record["original_path"]),
            Path(record["text_removed_path"]),
            Path(record["random_masked_path"]),
        )
        comparison = Image.new(
            "RGB", (panel_width * len(labels), row_height), "white"
        )
        draw = ImageDraw.Draw(comparison)

        for column, (label, path) in enumerate(zip(labels, paths)):
            with Image.open(path) as opened:
                preview = opened.convert("RGB")
                preview.thumbnail((panel_width, panel_height))

            left = column * panel_width + (panel_width - preview.width) // 2
            top = label_height + (panel_height - preview.height) // 2
            comparison.paste(preview, (left, top))
            draw.text(
                (column * panel_width + 8, 8),
                f"{label} | {record['id']}",
                fill="black",
                font=font,
            )

        comparison.save(comparison_dir / f"{record['id']}.png")
        sheet.paste(comparison, (0, index * row_height))

    sheet.save(destination / "mask_comparison_sheet.png")
    print(f"{group}: {len(records)} comparisons saved to {destination}", flush=True)



def build_comparison(images, image_id):
    """
    Input:
        images: Named Pillow images to compare.
        image_id: Identifier displayed in the comparison title.
    Output:
        comparison: Four-column image showing old and refined masking.
    """
    labels = (
        "Original",
        "Before refinement",
        "After refinement",
        "Refined random boxes",
    )
    width = 340
    height = 240
    header = 42
    comparison = Image.new(
        "RGB", (width * len(labels), height + header), "white"
    )
    draw = ImageDraw.Draw(comparison)
    font = ImageFont.load_default()
    for column, label in enumerate(labels):
        preview = ImageOps.contain(images[column], (width, height))
        x = column * width + (width - preview.width) // 2
        y = header + (height - preview.height) // 2
        comparison.paste(preview, (x, y))
        draw.text((column * width + 8, 8), label, fill="black", font=font)
        draw.text((column * width + 8, 23), image_id, fill="black", font=font)
    return comparison

def compare_images(source_dir, output_dir, image_ids, mask_padding, crop_margin):
    """
    Input:
        source_dir: OCR sample directory containing splits and annotations.
        output_dir: Destination for visual and metadata comparisons.
        image_ids: Image identifiers to examine.
        mask_padding: Pixel padding around scene-text boxes.
        crop_margin: Fractional vertical margin around metatext cropping.
    Output:
        reports: Per-image label changes and crop geometry.
    """
    frame = pd.read_parquet(source_dir / "splits.parquet")
    by_id = load_ocr_detections(source_dir / "ocr_text.json")
    rows = frame.assign(id=frame["id"].astype(str)).set_index("id")
    output_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    comparison_images = []

    for image_id in image_ids:
        if image_id not in rows.index or image_id not in by_id:
            raise ValueError(f"Image {image_id} not found in {source_dir}")
        row = rows.loc[image_id]
        if isinstance(row, pd.DataFrame):
            raise ValueError(f"Duplicate image ID: {image_id}")
        image_path = C.OSV5M / str(row["image_path"])
        if not image_path.is_file():
            raise FileNotFoundError(
                f"Missing {image_path}; download the selected test image first"
            )
        image = load_rgb_image(image_path)

        original = crop_and_mask_variants(
            image,
            by_id[image_id],
            seed=42,
            mask_padding=mask_padding,
            crop_margin=crop_margin,
            refine_labels=False,
        )
        updated = crop_and_mask_variants(
            image,
            by_id[image_id],
            seed=42,
            mask_padding=mask_padding,
            crop_margin=crop_margin,
            refine_labels=True,
        )
        images = tuple(
            Image.fromarray(array) for array in (
                original["original"],
                original["text_removed"],
                updated["text_removed"],
                updated["random_masked"],
            )
        )
        comparison = build_comparison(images, image_id)
        comparison.save(output_dir / f"{image_id}_comparison.png")
        comparison_images.append(comparison)
        report = {
            "image_id": image_id,
            "original_detections": by_id[image_id],
            "refined_detections": updated["refined_detections"],
            "label_changes": updated["label_changes"],
            "before_crop_xyxy": original["crop_xyxy"],
            "after_crop_xyxy": updated["crop_xyxy"],
            "before_mask_boxes_xyxy": original["mask_xyxy"],
            "after_mask_boxes_xyxy": updated["mask_xyxy"],
            "random_mask_complete": updated["random_mask_complete"],
        }
        reports.append(report)
        print(
            f"Image {image_id}: {len(updated['label_changes'])} label changes; "
            f"crop {original['crop_xyxy']} -> {updated['crop_xyxy']}",
            flush=True,
        )

    sheet = Image.new(
        "RGB",
        (comparison_images[0].width, sum(item.height for item in comparison_images)),
        "white",
    )
    y_offset = 0
    for comparison in comparison_images:
        sheet.paste(comparison, (0, y_offset))
        y_offset += comparison.height
    sheet.save(output_dir / "comparison_sheet.png")
    (output_dir / "label_refinement_report.json").write_text(
        json.dumps(reports, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return reports

def main():
    """
    Input:
        None: Reads command-line options for the smoke test.
    Output:
        result: Creates three categorized, masked image datasets and comparisons.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-output", default="ocr_test_18k")
    parser.add_argument("--output-name", default="ocr_mask_smoke_30_refined")
    parser.add_argument("--split", default="test")
    parser.add_argument("--per-group", type=int, default=10)
    parser.add_argument("--mask-padding", type=int, default=3)
    parser.add_argument("--crop-margin", type=float, default=0.03)
    parser.add_argument("--edge-fraction", type=float, default=0.15)
    parser.add_argument("--horizontal-gap-fraction", type=float, default=0.12)
    parser.add_argument("--vertical-gap-fraction", type=float, default=0.06)
    parser.add_argument(
        "--review-image-ids",
        nargs="+",
        default=None,
        help="Optional IDs for additional before/after refinement comparisons.",
    )
    args = parser.parse_args()
    if args.per_group < 1:
        parser.error("--per-group must be positive")

    source_dir = C.OUTPUT_DIR / args.source_output / args.split
    selected = select_images(
        source_dir,
        args.per_group,
        horizontal_gap_fraction=args.horizontal_gap_fraction,
        vertical_gap_fraction=args.vertical_gap_fraction,
    )
    write_subsets(selected, args.output_name, args.split)

    root = C.OUTPUT_DIR / "masked" / args.output_name / args.split
    for group in GROUPS:
        destination = root / group
        command = [
            sys.executable,
            "-u",
            "scripts/apply_ocr_masks.py",
            "--split",
            args.split,
            "--output-name",
            f"{args.output_name}_{group}",
            "--output-dir",
            str(destination),
            "--mask-padding",
            str(args.mask_padding),
            "--crop-margin",
            str(args.crop_margin),
            "--edge-fraction",
            str(args.edge_fraction),
            "--horizontal-gap-fraction",
            str(args.horizontal_gap_fraction),
            "--vertical-gap-fraction",
            str(args.vertical_gap_fraction),
        ]
        print(f"Processing {group}: {len(selected[group])} images", flush=True)
        subprocess.run(command, check=True)
        generate_comparisons(destination, group)

    if args.review_image_ids:
        review_output = root / "refinement_review"
        compare_images(
            source_dir,
            review_output,
            args.review_image_ids,
            args.mask_padding,
            args.crop_margin,
        )
        print(f"Saved before/after review under {review_output}", flush=True)

    print(f"Finished {len(GROUPS) * args.per_group} images: {root}", flush=True)


if __name__ == "__main__":
    main()
