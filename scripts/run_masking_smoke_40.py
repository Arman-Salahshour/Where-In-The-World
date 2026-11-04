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

import g07.constants as C
from g07.masking import refine_metatext_labels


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
    edge_fraction=0.15,
):
    """
    Input:
        source_dir: OCR sample directory with splits.parquet and ocr_text.json.
        number_per_group: Number of downloaded images required per category.
        horizontal_gap_fraction: Horizontal proximity limit relative to width.
        vertical_gap_fraction: Vertical proximity limit relative to height.
        edge_fraction: Edge fraction passed to the refinement function.
    Output:
        selected: Mapping of categories to selected image records.
    """
    frame = pd.read_parquet(source_dir / "splits.parquet")
    annotations = json.loads((source_dir / "ocr_text.json").read_text(encoding="utf-8"))
    annotations_by_id = {
        str(record["image_id"]): record for record in annotations
    }
    selected = {group: [] for group in GROUPS}
    used_ids = set()

    for _, row in frame.iterrows():
        image_id = str(row["id"])
        if image_id in used_ids:
            continue
        record = annotations_by_id.get(image_id)
        if record is None:
            continue
        image_path = C.OSV5M / str(row["image_path"])
        if not image_path.is_file():
            continue
        with Image.open(image_path) as opened:
            width, height = opened.size

        refined_detections, _ = refine_metatext_labels(
            record["detections"],
            width,
            height,
            horizontal_gap_fraction=horizontal_gap_fraction,
            vertical_gap_fraction=vertical_gap_fraction,
            edge_fraction=edge_fraction,
        )
        group = classify_detections(refined_detections)
        if len(selected[group]) >= number_per_group:
            continue
        # Preserve original annotations; the masking script refines them itself.
        selected[group].append((row.to_dict(), record))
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
    args = parser.parse_args()
    if args.per_group < 1:
        parser.error("--per-group must be positive")

    source_dir = C.OUTPUT_DIR / args.source_output / args.split
    selected = select_images(
        source_dir,
        args.per_group,
        horizontal_gap_fraction=args.horizontal_gap_fraction,
        vertical_gap_fraction=args.vertical_gap_fraction,
        edge_fraction=args.edge_fraction,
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

    print(f"Finished {len(GROUPS) * args.per_group} images: {root}", flush=True)


if __name__ == "__main__":
    main()
