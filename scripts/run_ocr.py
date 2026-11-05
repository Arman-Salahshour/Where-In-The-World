"""Detect and mask OCR text in the A1 OSV-5M sample; save J1 boxes and examples.

python scripts/run_ocr.py --split test --examples 10
"""

import argparse
import json

import numpy as np
from PIL import Image, ImageDraw
from tqdm import tqdm

import g07.constants as C
from g07.data.osv5m import load_splits
from g07.interfaces import save_boxes
from g07.masking import apply_blackout, apply_blur, boxes_to_mask
from g07.ocr import detect_text, detection_fraction


def save_examples(image, item, output_dir, padding, blur_radius):
    """
    Input:
        image: RGB uint8 NumPy array
        item: J1 ImageBoxes for this image
        output_dir: destination directory for the example
        padding: mask padding in pixels
        blur_radius: Gaussian blur radius
    Output:
        return_value: None; writes an overlay and two masked images
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    mask = boxes_to_mask(item.width, item.height, item.boxes, padding)

    overlay = Image.fromarray(image.copy())
    draw = ImageDraw.Draw(overlay)
    for box in item.boxes:
        draw.rectangle(box.xyxy, outline="red", width=2)
        draw.text((box.xyxy[0], max(0, box.xyxy[1] - 12)), f"{box.score:.2f}", fill="red")

    overlay.save(output_dir / "overlay.png")
    Image.fromarray(apply_blackout(image, mask)).save(output_dir / "blackout.png")
    Image.fromarray(apply_blur(image, mask, radius=blur_radius)).save(output_dir / "blur.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--confidence", type=float, default=0.3)
    parser.add_argument("--padding", type=int, default=2)
    parser.add_argument("--blur-radius", type=float, default=9)
    parser.add_argument("--examples", type=int, default=10)
    parser.add_argument("--max-images", type=int, default=None)
    args = parser.parse_args()

    if not 0 <= args.confidence <= 1:
        parser.error("--confidence must be between 0 and 1")
    if args.padding < 0 or args.blur_radius <= 0 or args.examples < 0:
        parser.error("padding/examples must be non-negative and blur radius positive")
    if args.max_images is not None and args.max_images < 1:
        parser.error("--max-images must be positive")

    import easyocr

    splits = load_splits()
    rows = splits[splits.split == args.split]
    if args.max_images is not None:
        rows = rows.head(args.max_images)
    if rows.empty:
        parser.error(f"no images found for split {args.split!r}")

    output_dir = C.OUTPUT_DIR / "ocr" / args.split
    output_dir.mkdir(parents=True, exist_ok=True)
    reader = easyocr.Reader(["en"], gpu=False)
    items = []
    failed = []

    for row in tqdm(rows.itertuples(index=False), total=len(rows), desc="OCR"):
        path = C.OSV5M / row.image_path
        try:
            with Image.open(path) as source:
                image = np.asarray(source.convert("RGB"))
            item = detect_text(image, reader, str(row.id), args.confidence)
        except (OSError, ValueError, RuntimeError) as exc:
            failed.append({"image_id": str(row.id), "error": str(exc)})
            continue

        items.append(item)
        if len(items) <= args.examples:
            save_examples(
                image,
                item,
                output_dir / "examples" / str(row.id),
                args.padding,
                args.blur_radius,
            )

    save_boxes(items, output_dir / "boxes.json")
    text_images = sum(bool(item.boxes) for item in items)
    stats = {
        "split": args.split,
        "images_requested": len(rows),
        "images_processed": len(items),
        "images_failed": len(failed),
        "images_with_text": text_images,
        "text_fraction": detection_fraction(items),
        "total_boxes": sum(len(item.boxes) for item in items),
        "confidence_threshold": args.confidence,
        "failed": failed,
    }
    (output_dir / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
    print("->", output_dir)


if __name__ == "__main__":
    main()
