"""Build an OCR-balanced OSV-5M subset without changing the shared sample.

Example:
    python scripts/make_ocr_sample.py --with-text 500 --without-text 500 --shards 00 01 --gpu

The random candidate ordering uses the same pandas random_state/seed approach as
make_sample.py. OCR is applied to full-resolution images, before GeoCLIP transforms.
"""

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

import g07.constants as C
from g07.data.osv5m import list_shard, load_splits, metadata_rows
from g07.interfaces import save_boxes
from g07.ocr import detect_text


def reservoir_add(bucket, entry, seen, limit, rng):
    """Uniformly retain `limit` examples from `seen` occurrences of this class."""
    if len(bucket) < limit:
        bucket.append(entry)
    else:
        index = int(rng.integers(seen))
        if index < limit:
            bucket[index] = entry


def collect_balanced(candidates, read_image, reader, with_text, without_text, confidence, seed):
    """Iterate random candidates until both quotas; retain uniform samples per class.

    Returns selected (metadata, ImageBoxes) pairs and stats. Failed OCRs do not
    count towards either quota. `read_image(row)` must return an RGB array.
    """
    rng = np.random.default_rng(seed)
    buckets = {True: [], False: []}
    seen = {True: 0, False: 0}
    failures = []
    scanned = 0
    for row in tqdm(candidates, desc="OCR candidates"):
        if seen[True] >= with_text and seen[False] >= without_text:
            break
        scanned += 1
        try:
            image = read_image(row)
            item = detect_text(image, reader, str(row["id"]), confidence)
        except (OSError, ValueError, RuntimeError, zipfile.BadZipFile) as exc:
            failures.append({"image_id": str(row["id"]), "error": str(exc)})
            continue
        has_text = bool(item.boxes)
        seen[has_text] += 1
        limit = with_text if has_text else without_text
        reservoir_add(buckets[has_text], (row, item), seen[has_text], limit, rng)

    selected = buckets[True] + buckets[False]
    # Shuffle the final set independently of class and detection order.
    rng.shuffle(selected)
    return selected, {
        "candidates_examined": scanned,
        "images_ocr_processed": sum(seen.values()),
        "detected_with_text": seen[True],
        "detected_without_text": seen[False],
        "selected_with_text": len(buckets[True]),
        "selected_without_text": len(buckets[False]),
        "target_with_text": with_text,
        "target_without_text": without_text,
        "failed_count": len(failures),
        "failed": failures,
        "targets_met": seen[True] >= with_text and seen[False] >= without_text,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-text", type=int, required=True)
    parser.add_argument("--without-text", type=int, required=True)
    parser.add_argument("--split", choices=("train", "val", "test"), default="train",
                        help="Source dataset split; val uses train shard pool, like make_sample")
    parser.add_argument("--source", choices=("shards", "sample"), default="shards",
                        help="Randomize whole shard pool (default) or the existing shared sample")
    parser.add_argument("--shards", nargs="+", default=list(C.SHARDS))
    parser.add_argument("--seed", type=int, default=C.SEED)
    parser.add_argument("--confidence", type=float, default=0.3)
    parser.add_argument("--gpu", action="store_true", help="Use GPU for EasyOCR if available")
    parser.add_argument("--output-name", default="ocr_balanced",
                        help="Subfolder name under output/ and input/osv5m/images/")
    args = parser.parse_args()
    if args.with_text < 0 or args.without_text < 0 or not (args.with_text + args.without_text):
        parser.error("quotas must be nonnegative, with at least one positive")
    if not 0 <= args.confidence <= 1:
        parser.error("--confidence must be in [0, 1]")
    if not args.output_name or Path(args.output_name).name != args.output_name or args.output_name in (".", "..", "sample"):
        parser.error("--output-name must be a safe single directory name other than 'sample'")

    import easyocr

    zips = []
    try:
        if args.source == "sample":
            frame = load_splits()
            frame = frame[frame.split == args.split].copy()
            if frame.empty:
                parser.error("No matching rows in the existing sample")

            def read_bytes(row):
                return (C.OSV5M / row["image_path"]).read_bytes()
        else:
            # OSV-5M has official train/test sets; validation is drawn from train.
            official_split = "test" if args.split == "test" else "train"
            members = {}
            for shard in args.shards:
                zf, names = list_shard(official_split, shard)
                zips.append(zf)
                for image_id, member_name in names.items():
                    members[image_id] = (zf, member_name)
            if not members:
                parser.error("No images found in selected shards")
            frame = metadata_rows(official_split, set(members), tuple(args.shards))
            frame = frame[frame.id.isin(members)].drop_duplicates(subset="id").copy()

            # Prevent a new train set from sharing sequences with the existing
            # validation/test sample if such a sample is available.
            if args.split == "train" and C.SPLITS_PATH.exists():
                shared = load_splits()
                holdout = shared[shared.split.isin(("val", "test"))]
                frame = frame[~frame.sequence.isin(holdout.sequence)]

            def read_bytes(row):
                zf, member_name = members[str(row["id"])]
                return zf.read(member_name)

        if frame.empty:
            parser.error("No eligible candidates")
        # Identical seeded pandas randomization as the shared sampling pipeline.
        frame = frame.sample(frac=1, random_state=args.seed)
        candidates = frame.to_dict("records")
        from io import BytesIO

        def read_image(row):
            with Image.open(BytesIO(read_bytes(row))) as src:
                return np.asarray(src.convert("RGB"))

        reader = easyocr.Reader(["en"], gpu=args.gpu)
        selected, stats = collect_balanced(candidates, read_image, reader,
                                           args.with_text, args.without_text,
                                           args.confidence, args.seed)

        out_dir = C.OUTPUT_DIR / args.output_name / args.split
        image_dir = C.OSV5M / "images" / args.output_name / args.split
        out_dir.mkdir(parents=True, exist_ok=True)
        image_dir.mkdir(parents=True, exist_ok=True)
        output_rows = []
        boxes = []
        for row, item in tqdm(selected, desc="Save selected images"):
            target = image_dir / f"{row['id']}.jpg"
            target.write_bytes(read_bytes(row))
            record = dict(row)
            record["split"] = args.split
            record["image_path"] = str(target.relative_to(C.OSV5M))
            record["has_text"] = bool(item.boxes)
            record["n_text_boxes"] = len(item.boxes)
            output_rows.append(record)
            boxes.append(item)

        # Preserve all original OSV metadata, plus the OCR labels.
        result = pd.DataFrame(output_rows)
        result.to_parquet(out_dir / "splits.parquet", index=False)
        save_boxes(boxes, out_dir / "boxes.json")
        stats.update({"split": args.split, "source": args.source, "shards": args.shards,
                      "seed": args.seed, "confidence_threshold": args.confidence,
                      "candidate_pool_size": len(candidates)})
        (out_dir / "stats.json").write_text(json.dumps(stats, indent=2))
        print(json.dumps(stats, indent=2))
        print("->", out_dir)
        if not stats["targets_met"]:
            print("WARNING: candidate pool exhausted before all quotas were met; see stats.json")
    finally:
        for zf in zips:
            zf.close()


if __name__ == "__main__":
    main()
