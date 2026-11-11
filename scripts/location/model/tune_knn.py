"""Tune the kNN model one setting at a time.

Start from the default KnnConfig. For each setting in SEARCH, in order, score one predictor per
candidate value, keep the value that is best on val for the metric in METRIC, and go on to the next
setting with that value fixed. The point rule and the neighbours decide the distance, so they are
chosen by the val median distance. The width of the blobs and the uniform part only change the
density, so they are chosen by the val NLL. Every run is also scored on test, but test never decides
anything.

Writes tuning.csv (one line per run) and best_config.json into --output-dir, by default
output/location/knn/tuning/.
"""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import pandas as pd

import g07.constants as C
from g07.data.embeddings import load_embedding_set
from g07.location.metrics import evaluate_predictions
from g07.location.model import knn
from g07.location.model.knn import KnnConfig, KnnModel, KnnPredictor

SEARCH = {
    "point": ["medoid", "mean"],
    "k": [1, 5, 10, 20, 50, 100],
    "temperature": [0.01, 0.02, 0.05, 0.1, 1.0],
    "bandwidth_km": [25.0, 50.0, 100.0, 200.0, 300.0, 500.0, 1000.0],
    "uniform_weight": [0.0, 0.01, 0.05, 0.1, 0.2, 0.3],
}
METRIC = {  # lower is better for both
    "point": "haversine_km_median",
    "k": "haversine_km_median",
    "temperature": "haversine_km_median",
    "bandwidth_km": "nll",
    "uniform_weight": "nll",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    default_dir = C.OUTPUT_DIR / "location" / knn.NAME / "tuning"
    parser.add_argument("--output-dir", type=Path, default=default_dir)
    parser.add_argument("--n-train", type=int, default=500_000, help="number of train images")
    parser.add_argument("--n-eval", type=int, default=C.N_EVAL, help="val and test images scored")
    parser.add_argument("--device", default=None, help="cpu or cuda, default: cuda if there is one")
    return parser.parse_args()


def score(model: KnnModel, config: KnnConfig, data) -> dict[str, float]:
    scores = {}
    for split in ("val", "test"):
        subset = data.select(split)
        predictions = KnnPredictor(model, config).predict(subset.embeddings, subset.ids)
        rows, _ = evaluate_predictions(subset, predictions, knn.NAME, split)
        scores.update({f"{split}_{row.metric}": row.value for row in rows})
    return scores


def main() -> None:
    args = parse_args()
    data = load_embedding_set(args.n_train, n_val=args.n_eval, n_test=args.n_eval)
    model = KnnModel(data.select("train"), args.device)

    rows, best = [], KnnConfig()
    for setting, values in SEARCH.items():
        sweep = []
        for value in values:
            config = replace(best, **{setting: value})
            row = {"setting": setting, "value": str(value), **score(model, config, data)}
            row.update(asdict(config))
            sweep.append(row)
            rows.append(row)
            metric = METRIC[setting]
            print(
                f"{setting}={value}: val {row[f'val_{metric}']:.3f}, "
                f"test {row[f'test_{metric}']:.3f} ({metric})",
                flush=True,
            )
        winner = min(sweep, key=lambda row: row[f"val_{METRIC[setting]}"])
        best = replace(best, **{setting: winner[setting]})

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output_dir / "tuning.csv", index=False)
    (args.output_dir / "best_config.json").write_text(json.dumps(asdict(best), indent=2))
    print("best config:", asdict(best))


if __name__ == "__main__":
    main()
