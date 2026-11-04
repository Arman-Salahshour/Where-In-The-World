"""Evaluate original, cropped, OCR-masked, and random-masked geolocation images."""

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
from g07.masking import crop_and_mask_variants
from g07.models.baselines import MLP

from apply_ocr_masks import load_ocr_detections
from apply_ocr_masks import stable_seed


CONDITIONS = ("original", "cropped", "text_removed", "random_masked")


def metrics(frame):
    """
    Input:
        frame: Long-form predictions for each masking condition.
    Output:
        summary: Per-group metrics comparing masking conditions.
    """
    output = []
    for (group, condition), part in frame.groupby(
        ["group", "condition"], sort=False
    ):
        labeled = part[part["country"].notna() & (part["country"] != "")]
        output.append({
            "group": group,
            "condition": condition,
            "n_images": len(part),
            "n_labeled": len(labeled),
            "accuracy": (
                float((labeled.prediction == labeled.country).mean())
                if len(labeled) else None
            ),
            "prediction_change_rate": float(part.changed.mean()),
            "mean_original_class_probability_change": float(
                part.original_class_prob_change.mean()
            ),
            "mean_mask_fraction": float(part.mask_fraction.mean()),
            "mean_crop_fraction": float(part.crop_fraction.mean()),
        })
    return pd.DataFrame(output)


def evaluate_batch(prepared, encoder, classifier, checkpoint, countries, device):
    """
    Input:
        prepared: Items holding four image-transformed masking conditions.
        encoder: GeoCLIP image encoder.
        classifier: Trained country classifier.
        checkpoint: Baseline parameters, including embedding dimension.
        countries: Country labels corresponding to prediction scores.
        device: Torch inference device.
    Output:
        records: Long-form model predictions for the batch.
    """
    tensors = torch.stack([
        tensor
        for item in prepared
        for tensor in item["tensors"]
    ]).to(device)
    with torch.inference_mode():
        embeddings = encoder(tensors)
        if embeddings.shape[1] != checkpoint["input_dim"]:
            raise ValueError("Classifier and GeoCLIP embedding dimensions differ")
        probabilities = torch.softmax(classifier(embeddings), dim=1)
        probabilities = probabilities.cpu().numpy().reshape(
            len(prepared), len(CONDITIONS), len(countries)
        )

    records = []
    for item, scores in zip(prepared, probabilities, strict=True):
        baseline_class = int(scores[0].argmax())
        for index, condition in enumerate(CONDITIONS):
            predicted = int(scores[index].argmax())
            records.append({
                "id": item["id"],
                "country": item["country"],
                "group": item["group"],
                "condition": condition,
                "prediction": countries[predicted],
                "confidence": float(scores[index, predicted]),
                "changed": predicted != baseline_class,
                "original_class_prob_change": float(
                    scores[index, baseline_class] - scores[0, baseline_class]
                ),
                "mask_fraction": (
                    item["mask_fraction"]
                    if condition in ("text_removed", "random_masked") else 0.0
                ),
                "crop_fraction": (
                    item["crop_fraction"] if condition != "original" else 0.0
                ),
            })
    return records


def main():
    """
    Input:
        None: CLI paths and masking configuration.
    Output:
        result: Writes prediction comparisons and pilot metrics.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--w3-dir",
        type=Path,
        default=Path("output/ocr_test_18k"),
    )
    parser.add_argument("--split", default="test")
    parser.add_argument(
        "--checkpoint", type=Path,
        default=Path("output/baselines/country_mlp.pt"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("output/masking_pilot"))
    parser.add_argument(
        "--device", choices=("cpu", "cuda"),
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mask-padding", type=int, default=3)
    parser.add_argument("--crop-margin", type=float, default=0.03)
    parser.add_argument("--edge-fraction", type=float, default=0.15)
    parser.add_argument("--horizontal-gap-fraction", type=float, default=0.12)
    parser.add_argument("--vertical-gap-fraction", type=float, default=0.06)
    parser.add_argument("--no-refine-labels", action="store_true")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable; use --device cpu")
    if args.batch_size < 1 or args.mask_padding < 0:
        parser.error("batch size must be positive and mask padding nonnegative")

    source = args.w3_dir / args.split
    sample = pd.read_parquet(source / "splits.parquet")
    annotations = load_ocr_detections(source / "ocr_text.json")
    if not {"id", "image_path", "country"}.issubset(sample.columns):
        raise ValueError("splits.parquet is missing id, image_path or country")
    if sample.id.astype(str).duplicated().any():
        raise ValueError("duplicate image IDs in sample")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    countries = checkpoint["countries"]
    classifier = MLP(checkpoint["input_dim"], len(countries))
    classifier.load_state_dict(checkpoint["state_dict"])
    classifier = classifier.to(args.device).eval()
    encoder = load_geo_encoder(args.device).eval()

    records = []
    batch = []
    incomplete_controls = 0
    for row in sample.itertuples(index=False):
        image_id = str(row.id)
        if image_id not in annotations:
            raise ValueError(f"Missing OCR annotations for image {image_id}")
        path = C.OSV5M / str(row.image_path)
        with Image.open(path) as opened:
            image = np.asarray(opened.convert("RGB"))
        variants = crop_and_mask_variants(
            image, annotations[image_id], seed=stable_seed(image_id, args.seed),
            mask_padding=args.mask_padding, crop_margin=args.crop_margin,
            edge_fraction=args.edge_fraction,
            refine_labels=not args.no_refine_labels,
            horizontal_gap_fraction=args.horizontal_gap_fraction,
            vertical_gap_fraction=args.vertical_gap_fraction,
        )
        if not variants["random_mask_complete"]:
            incomplete_controls += 1
            continue
        height, width = image.shape[:2]
        crop_fraction = (variants["top_pixels"] + variants["bottom_pixels"]) / height
        cropped_pixels = variants["cropped"].shape[0] * variants["cropped"].shape[1]
        mask_fraction = variants["text_mask_pixels"] / cropped_pixels
        batch.append({
            "id": image_id,
            "country": str(row.country) if pd.notna(row.country) else "",
            "group": "with_text" if annotations[image_id] else "without_text",
            "mask_fraction": mask_fraction,
            "crop_fraction": crop_fraction,
            "tensors": [
                image_transforms(Image.fromarray(variants[condition]))
                for condition in CONDITIONS
            ],
        })
        if len(batch) >= args.batch_size:
            records.extend(evaluate_batch(
                batch, encoder, classifier, checkpoint, countries, args.device
            ))
            batch.clear()
    if batch:
        records.extend(evaluate_batch(
            batch, encoder, classifier, checkpoint, countries, args.device
        ))
    if not records:
        raise ValueError("No images were evaluated")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    detail = pd.DataFrame(records)
    detail.to_csv(args.output_dir / "predictions.csv", index=False)
    summary = metrics(detail)
    summary.to_csv(args.output_dir / "comparison.csv", index=False)
    (args.output_dir / "metrics.json").write_text(
        summary.to_json(orient="records", indent=2), encoding="utf-8"
    )
    config = {
        "source": str(source),
        "checkpoint": str(args.checkpoint),
        "seed": args.seed,
        "mask_padding": args.mask_padding,
        "crop_margin": args.crop_margin,
        "edge_fraction": args.edge_fraction,
        "refine_labels": not args.no_refine_labels,
        "refinement_rule": "nearby_mixed_groups_become_metatext",
        "horizontal_gap_fraction": args.horizontal_gap_fraction,
        "vertical_gap_fraction": args.vertical_gap_fraction,
        "batch_size": args.batch_size,
        "conditions": CONDITIONS,
        "control_note": "random masks share the metatext crop with text removal",
        "n_images": len(sample),
        "n_evaluated": len(records) // len(CONDITIONS),
        "n_excluded_incomplete_random_controls": incomplete_controls,
    }
    (args.output_dir / "config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for axis, metric, heading in zip(
        axes,
        ("accuracy", "prediction_change_rate"),
        ("Country accuracy", "Prediction changes vs original"),
        strict=True,
    ):
        for group in ("with_text", "without_text"):
            part = summary[summary.group == group].set_index("condition")
            values = [
                part.loc[c, metric] if c in part.index else float("nan")
                for c in CONDITIONS
            ]
            axis.plot(CONDITIONS, values, marker="o", label=group)
        axis.set_title(heading)
        axis.set_ylabel("Rate")
        axis.set_ylim(0, 1)
        axis.tick_params(axis="x", rotation=20)
        axis.legend()
    fig.tight_layout()
    fig.savefig(args.output_dir / "comparison.png", dpi=160)
    plt.close(fig)
    print(f"Excluded {incomplete_controls} incomplete random-box controls")
    print(summary.to_string(index=False))
    print("Saved results to", args.output_dir)


if __name__ == "__main__":
    main()
