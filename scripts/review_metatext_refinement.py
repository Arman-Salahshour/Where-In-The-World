"""Compare original and refined metatext masking for selected test images."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from PIL import ImageDraw
from PIL import ImageFont
from PIL import ImageOps

import g07.constants as C
from g07.masking import crop_and_mask_variants


DEFAULT_IMAGE_IDS = (
    "407530314064527",
    "483609196302242",
    "1185268718977105",
)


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
    annotations = json.loads(
        (source_dir / "ocr_text.json").read_text(encoding="utf-8")
    )
    by_id = {str(item["image_id"]): item["detections"] for item in annotations}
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
        with Image.open(image_path) as opened:
            image = np.asarray(opened.convert("RGB"))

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
        None: Command-line dataset and image options.
    Output:
        result: Saves paired before/after masking comparisons and label reports.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-output", default="ocr_test_18k")
    parser.add_argument("--split", default="test")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output/masked/metatext_refinement_review/test"),
    )
    parser.add_argument("--image-ids", nargs="+", default=DEFAULT_IMAGE_IDS)
    parser.add_argument("--mask-padding", type=int, default=3)
    parser.add_argument("--crop-margin", type=float, default=0.03)
    args = parser.parse_args()
    compare_images(
        C.OUTPUT_DIR / args.source_output / args.split,
        args.output_dir,
        args.image_ids,
        args.mask_padding,
        args.crop_margin,
    )
    print(f"Saved comparisons to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
