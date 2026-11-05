"""B1: heatmap, deletion/insertion curves and DINO cue boxes for a few images, end to end."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure

import g07.interfaces as I
from g07.explain.attribution import get_patches, saliency
from g07.explain.cues import draw_boxes
from g07.explain.faithfulness import deletion_insertion, random_baseline
from g07.explain.plots import plot_curves, plot_gradients


def run_pipeline(
    model,
    images,
    image_ids: Sequence[str],
    out_dir: Path,
    split="test",
    method="grad",
    n_random=3,
    step=8,
    detect: Callable | None = None,
    originals: Sequence | None = None,
    true_countries: Sequence[str] | None = None,
):
    """
    Input:
        model: GeoClassifier or any module with .countries, pixels -> logits
        images: (B, 3, 224, 224) in [0, 1]
        image_ids: one id per image
        out_dir: everything is written here
        split: split name for the J1 result rows
        detect: optional cue detector, (original PIL image, image_id) -> J1 ImageBoxes
        originals: original PIL images, needed when detect is given
        true_countries: optional, only used in figure titles
    Output:
        table: one row per image with prediction and the four AUCs.
        Files: figures/<id>.png (heatmap + curves), auc.csv, results.json (J1 ResultRows),
        and with detect: boxes.json (J1 ImageBoxes) and figures/<id>_cues.png.
    """
    if detect is not None and (originals is None or len(originals) != len(images)):
        raise ValueError("detect needs one original image per input image")
    out_dir = Path(out_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    heatmaps, targets = saliency(model, images, method=method)
    # patch maps for the curves, pixel maps for the overlay figure
    patch_maps = get_patches(heatmaps)

    rows = []
    for i, image_id in enumerate(image_ids):
        result = deletion_insertion(model, images[i], patch_maps[i], targets[i], step=step)
        rand = random_baseline(model, images[i], targets[i], n_seeds=n_random, step=step)

        pred = model.countries[int(targets[i])]
        title = f"pred {pred}" + (f" | true {true_countries[i]}" if true_countries else "")
        fig = Figure(figsize=(15, 4.2))
        axes = fig.subplots(1, 3)
        plot_gradients(images[i], heatmaps[i], axes[0], title=title)
        plot_curves(result, rand, axes[1], axes[2])
        fig.savefig(fig_dir / f"{image_id}.png")

        rows.append(
            {
                "id": str(image_id),
                "pred": pred,
                "true": true_countries[i] if true_countries else "",
                "auc_del": result["auc_del"],
                "auc_del_random": rand["auc_del"],
                "auc_ins": result["auc_ins"],
                "auc_ins_random": rand["auc_ins"],
            }
        )

    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "auc.csv", index=False)

    name = f"B_saliency_{method}"
    results = [
        I.ResultRow(name, split, f"{metric}_mean", table[metric].mean(), n=len(table))
        for metric in ("auc_del", "auc_del_random", "auc_ins", "auc_ins_random")
    ]
    I.write_results(results, out_dir / "results.json", run_info={"method": method, "step": step})

    if detect is not None:
        boxes = [detect(original, str(i)) for original, i in zip(originals, image_ids, strict=True)]
        I.save_boxes(boxes, out_dir / "boxes.json")
        for original, item in zip(originals, boxes, strict=True):
            fig = Figure(figsize=(6, 4.5))
            draw_boxes(original, item, fig.subplots())
            fig.savefig(fig_dir / f"{item.image_id}_cues.png")

    return table
