"""Train the flow matching model on stored embeddings and score it on val and test.

    embeddings  ->  fit_flow on the train rows  ->  FlowPredictor on val and test
                ->  shared evaluation (median and mean km)  ->  run log for the report

Drawing samples is slow, so val and test are scored on a random subset of --n-eval images.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from g07.constants import EMBEDDINGS_PATH
from g07.evaluation import evaluate_predictions
from g07.interfaces import EmbeddingSet, ResultRow, write_results
from g07.location import runlog
from g07.location.flow_matching import FlowPredictor, fit_flow


def subsample(data: EmbeddingSet, n: int, rng: np.random.Generator) -> EmbeddingSet:
    """n random rows of data, or all of them if there are fewer."""
    if n >= len(data):
        return data
    rows = np.sort(rng.choice(len(data), size=n, replace=False))
    return EmbeddingSet(
        ids=[data.ids[i] for i in rows],
        embeddings=data.embeddings[rows],
        lat=data.lat[rows],
        lon=data.lon[rows],
        country=[data.country[i] for i in rows],
        split=[data.split[i] for i in rows],
    )


def score(predictor: FlowPredictor, data: EmbeddingSet, split: str, out: Path) -> list[ResultRow]:
    """Predict one split, save the km errors for the report and return the metric rows."""
    start = time.time()
    predictions = predictor.predict(data.embeddings, data.ids)
    rows, distances = evaluate_predictions(data, predictions, predictor.name, split)
    np.save(out / f"{predictor.name}_{split}_errors_km.npy", distances)
    print(f"  {split}: {len(data)} images in {time.time() - start:.0f} s")
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--embeddings", type=Path, default=EMBEDDINGS_PATH)
    parser.add_argument("--output-dir", type=Path, default=Path("output/location/flow_matching"))
    parser.add_argument("--steps", type=int, default=30000, help="training steps")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--n-samples", type=int, default=50, help="samples per image")
    parser.add_argument("--n-eval", type=int, default=2000, help="images scored per split")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tag", default="", help="short label of this experiment")
    parser.add_argument("--no-log", action="store_true", help="do not append to the run log")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    data = EmbeddingSet.load(args.embeddings)
    train = data.select("train")
    has_location = np.isfinite(train.lat) & np.isfinite(train.lon)
    locations = np.column_stack((train.lat, train.lon))[has_location]
    print(f"Training on {len(locations)} images for {args.steps} steps")

    start = time.time()
    net = fit_flow(
        train.embeddings[has_location],
        locations,
        steps=args.steps,
        lr=args.lr,
        batch_size=args.batch_size,
        seed=args.seed,
        verbose=True,
    )
    print(f"  trained in {time.time() - start:.0f} s")
    torch.save(net.state_dict(), args.output_dir / "flow_matching.pt")

    predictor = FlowPredictor(net, n_samples=args.n_samples, seed=args.seed)
    rows = []
    for split in ("val", "test"):
        rows += score(
            predictor, subsample(data.select(split), args.n_eval, rng), split, args.output_dir
        )

    run_info = vars(args) | {"data": args.embeddings, "n_train": len(locations)}
    write_results(
        rows,
        args.output_dir / "results.json",
        run_info=json.loads(json.dumps(run_info, default=str)),
    )
    for row in rows:
        print(f"  {row.split:5s} {row.metric:20s} {row.value:9.1f}")
    if not args.no_log:
        run_id = runlog.log_run(rows, run_info, args.output_dir, tag=args.tag)
        print(f"Logged as run {run_id}")


if __name__ == "__main__":
    main()
