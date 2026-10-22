"""W4 country-classifier text masking pilot on the W3 balanced OCR subset."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

import g07.constants as C
from g07.data.encoder import load_geo_encoder
from g07.data.osv5m import image_transforms
from g07.interfaces import load_boxes
from g07.masking import apply_blackout, boxes_to_mask, random_area_matched_mask
from g07.models.baselines import MLP


def metrics(frame):
    output = []
    for (group, condition), part in frame.groupby(["group", "condition"], sort=False):
        with_reference = part[part["country"].notna() & (part["country"] != "")]
        output.append({
            "group": group,
            "condition": condition,
            "n_images": len(part),
            "n_labeled": len(with_reference),
            "accuracy": float((with_reference.prediction == with_reference.country).mean())
                        if len(with_reference) else None,
            "prediction_change_rate": float(part.changed.mean()),
            "mean_original_class_probability_change": float(part.original_class_prob_change.mean()),
            "mean_mask_fraction": float(part.mask_fraction.mean()),
        })
    return pd.DataFrame(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--w3-dir", type=Path, default=Path("output/ocr_balanced"))
    parser.add_argument("--split", default="train")
    parser.add_argument("--checkpoint", type=Path, default=Path("output/baselines/country_mlp.pt"))
    parser.add_argument("--output-dir", type=Path, default=Path("output/masking_pilot"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mask-padding", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is not available; use --device cpu")
    if args.batch_size < 1 or args.mask_padding < 0:
        parser.error("batch size must be positive; padding must be non-negative")

    src = args.w3_dir / args.split
    sample = pd.read_parquet(src / "splits.parquet")
    boxes = load_boxes(src / "boxes.json")
    box_map = {b.image_id: b for b in boxes}
    if len(box_map) != len(boxes) or sample.id.astype(str).duplicated().any():
        raise ValueError("duplicate image IDs in W3 sample or boxes")
    if not set(sample.id.astype(str)).issubset(box_map):
        raise ValueError("OCR boxes missing for some W3 images")
    if not {"id", "image_path", "country", "has_text"}.issubset(sample.columns):
        raise ValueError("W3 splits.parquet missing required columns")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    countries = checkpoint["countries"]
    classifier = MLP(checkpoint["input_dim"], len(countries))
    classifier.load_state_dict(checkpoint["state_dict"])
    classifier = classifier.to(args.device).eval()
    encoder = load_geo_encoder(args.device).eval()

    # Preserve rows in deterministic order. Random masks are seeded per run and
    # generated exactly once per image, regardless of model batching.
    rng = np.random.default_rng(args.seed)
    records, prepared = [], []
    skipped_masks = []
    for row in sample.itertuples(index=False):
        image_id = str(row.id)
        with Image.open(C.OSV5M / row.image_path) as opened:
            image = np.asarray(opened.convert("RGB"))
        h, w = image.shape[:2]
        item = box_map[image_id]
        if (item.width, item.height) != (w, h):
            raise ValueError(f"OCR box dimensions don't match image: {image_id}")
        text_mask = boxes_to_mask(w, h, item.boxes, padding=args.mask_padding)
        detected = bool(item.boxes)
        if detected != bool(row.has_text):
            raise ValueError(f"OCR label and boxes disagree for {image_id}")
        random_mask = random_area_matched_mask(text_mask, rng)
        if random_mask.sum() != text_mask.sum():
            skipped_masks.append(image_id)
            continue
        variants = [image, apply_blackout(image, text_mask), apply_blackout(image, random_mask)]
        prepared.append((image_id, str(row.country) if pd.notna(row.country) else "",
                         "with_text" if detected else "without_text",
                         (0.0, float(text_mask.mean()), float(random_mask.mean())),
                         [image_transforms(Image.fromarray(variant)) for variant in variants]))

    if not prepared:
        raise ValueError("No images could be evaluated with area-matched random masks")

    predictions = []
    for offset in range(0, len(prepared), args.batch_size):
        batch = prepared[offset:offset + args.batch_size]
        tensors = torch.stack([tensor for *_, variants in batch for tensor in variants]).to(args.device)
        with torch.inference_mode():
            embeddings = encoder(tensors)
            if embeddings.shape[1] != checkpoint["input_dim"]:
                raise ValueError("W1 classifier and GeoCLIP embedding dimensions differ")
            probabilities = torch.softmax(classifier(embeddings), dim=1).cpu().numpy()
        predictions.extend(probabilities.reshape(len(batch), 3, len(countries)))

    for (image_id, country, group, mask_areas, _), probs in zip(prepared, predictions, strict=True):
        baseline_class = int(probs[0].argmax())
        for index, condition in enumerate(("original", "text_masked", "random_masked")):
            predicted = int(probs[index].argmax())
            records.append({
                "id": image_id, "country": country, "group": group,
                "condition": condition, "prediction": countries[predicted],
                "confidence": float(probs[index, predicted]),
                "changed": predicted != baseline_class,
                "original_class_prob_change": float(probs[index, baseline_class] - probs[0, baseline_class]),
                "mask_fraction": mask_areas[index],
            })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    detail = pd.DataFrame(records)
    detail.to_csv(args.output_dir / "predictions.csv", index=False)
    summary = metrics(detail)
    summary.to_csv(args.output_dir / "comparison.csv", index=False)
    (args.output_dir / "metrics.json").write_text(summary.to_json(orient="records", indent=2))
    (args.output_dir / "skipped_masks.json").write_text(json.dumps(skipped_masks, indent=2))
    config = {"w3_dir": str(src), "checkpoint": str(args.checkpoint), "device": args.device,
              "seed": args.seed, "mask_padding": args.mask_padding, "batch_size": args.batch_size,
              "mask_method": "blackout", "random_method": "random relocated connected-region bounding rectangles, 100 attempts",
              "encoder": "GeoCLIP image_encoder", "n_images": len(prepared),
              "n_images_requested": len(sample), "n_skipped_masks": len(skipped_masks),
              "n_countries": len(countries)}
    (args.output_dir / "config.json").write_text(json.dumps(config, indent=2))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    conditions = ("original", "text_masked", "random_masked")
    for ax, metric, title in zip(axes, ("accuracy", "prediction_change_rate"),
                                 ("Country accuracy", "Predictions changed vs original")):
        for group in ("with_text", "without_text"):
            sub = summary[summary.group == group].set_index("condition")
            values = [sub.loc[c, metric] if c in sub.index else float("nan") for c in conditions]
            ax.plot(conditions, values, marker="o", label=group)
        ax.set_title(title)
        ax.set_ylabel("Rate")
        ax.set_ylim(0, 1)
        ax.tick_params(axis="x", rotation=20)
        ax.legend()
    fig.tight_layout()
    fig.savefig(args.output_dir / "comparison.png", dpi=160)
    plt.close(fig)
    print(summary.to_string(index=False))
    print("Saved results to", args.output_dir)


if __name__ == "__main__":
    main()
