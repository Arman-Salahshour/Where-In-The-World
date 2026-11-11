"""D1 results: the A placeholder (kNN on embeddings) next to the W1 baselines, and one test image
as a world map with a heatmap of its predicted location.

python scripts/run_results.py

Needs make embeddings and make baselines. Writes output/results/ (results.json, results.csv,
predictions) and output/figures/world_map_<id>.png.
"""

import argparse
import os
from dataclasses import asdict
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

import g07.constants as C  # noqa: E402
import g07.interfaces as I  # noqa: E402
from g07.data.embeddings import load_embedding_set  # noqa: E402
from g07.data.osv5m import load_splits, read_image  # noqa: E402
from g07.location.metrics import evaluate_predictions  # noqa: E402
from g07.location.model.knn import KnnConfig, KnnModel, KnnPredictor  # noqa: E402
from g07.location.sphere import haversine_km  # noqa: E402
from g07.location.viz.static_map import plot_prediction_map  # noqa: E402
from g07.plotting import set_theme  # noqa: E402


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--n-train", type=int, default=100_000)
    parser.add_argument("--n-eval", type=int, default=C.N_EVAL)
    parser.add_argument("--baselines-dir", type=Path, default=C.OUTPUT_DIR / "baselines")
    parser.add_argument("--out-dir", type=Path, default=C.OUTPUT_DIR / "results")
    parser.add_argument("--k", type=int, default=20, help="neighbours of the kNN placeholder")
    parser.add_argument("--image-index", type=int, default=0, help="test image for the map")
    args = parser.parse_args()
    set_theme()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. A placeholder on val and test
    emb = load_embedding_set(args.n_train, n_val=args.n_eval, n_test=args.n_eval)
    knn = KnnPredictor(KnnModel(emb.select("train")), KnnConfig(k=args.k))
    rows = []
    for split in ("val", "test"):
        subset = emb.select(split)
        if not len(subset):
            continue
        preds = knn.predict(subset.embeddings, subset.ids)
        I.save_predictions(preds, args.out_dir / f"{knn.name}_{split}_predictions.json")
        scored, _ = evaluate_predictions(subset, preds, knn.name, split)
        rows.extend(scored)

    # 2. W1 baselines, if trained
    baseline_results = args.baselines_dir / "results.json"
    if baseline_results.exists():
        _, baseline_rows = I.read_results(baseline_results)
        rows.extend(baseline_rows)
    else:
        print(f"no baseline results in {baseline_results}: run make baselines")

    # 3. one results table
    run_info = {"seed": C.SEED, "knn_k": knn.config.k}
    I.write_results(rows, args.out_dir / "results.json", run_info=run_info)
    table = pd.DataFrame([asdict(r) for r in rows])
    table.to_csv(args.out_dir / "results.csv", index=False)
    wide = table.pivot_table(index=["model", "split"], columns="metric", values="value")
    print(wide.round(3).to_string())

    # 4. one test image as a world map with the heatmap of its predicted location
    test = emb.select("test")
    i = args.image_index
    image_id = test.ids[i]
    pred = knn.predict(test.embeddings[i : i + 1], [image_id])[0]
    true_latlon = (float(test.lat[i]), float(test.lon[i]))
    has_truth = np.isfinite(true_latlon).all()

    locations = np.stack([emb.lat, emb.lon], axis=1)
    locations = locations[np.isfinite(locations).all(axis=1)]
    image_path = load_splits().set_index("id").loc[image_id, "image_path"]

    fig = Figure(figsize=(15, 4.6))
    ax_img, ax_map = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1, 2.4]})
    ax_img.imshow(read_image(image_path).convert("RGB"))
    ax_img.axis("off")
    ax_img.set_title(f"test image {image_id} ({test.country[i] or 'unknown country'})")

    plot_prediction_map(ax_map, pred, true_latlon if has_truth else None, locations)
    title = f"{knn.name}: density of the {knn.config.k} nearest training images"
    if has_truth:
        error = haversine_km(np.array(true_latlon), np.array(pred.point))
        title += f", point error {error:.0f} km"
    ax_map.set_title(title)

    C.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    map_path = C.FIGURES_DIR / f"world_map_{image_id}.png"
    fig.savefig(map_path)
    print("->", args.out_dir, "and", map_path)


if __name__ == "__main__":
    main()
