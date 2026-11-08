"""Run the kNN model on stored embeddings and score it on val and test.

    embeddings  ->  KnnModel (the train images)  ->  predictions on val and test

There is nothing to train, so there is no model.pt and no learning curve. Writes into
output/location/knn/: the predictions and per-image errors of val and test, results.json and
run_info.json. The runs of the data study (submit_data_study.sh) use --output-dir for their
own folder.

Every setting of knn.KnnConfig is a command line option, the default is the tuned value.
"""

import argparse
import json
import time
from dataclasses import asdict, fields
from pathlib import Path

import g07.constants as C
from g07.data.embeddings import load_embedding_set
from g07.interfaces import write_results
from g07.location.countries import CountryMap
from g07.location.model import knn
from g07.location.model.knn import KnnConfig, KnnModel, KnnPredictor
from g07.location.model.scoring import score_splits


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    default_dir = C.OUTPUT_DIR / "location" / knn.NAME
    parser.add_argument("--output-dir", type=Path, default=default_dir)
    parser.add_argument(
        "--n-train", type=int, default=C.TRAIN_SIZES[-1], help="number of train images"
    )
    parser.add_argument("--n-eval", type=int, default=C.N_EVAL, help="val and test images scored")
    parser.add_argument("--device", default=None, help="cpu or cuda, default: cuda if there is one")
    defaults = KnnConfig()
    for field in fields(defaults):
        value = getattr(defaults, field.name)
        parser.add_argument(f"--{field.name.replace('_', '-')}", type=type(value), default=value)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = KnnConfig(**{f.name: getattr(args, f.name) for f in fields(KnnConfig)})
    data = load_embedding_set(args.n_train, n_val=args.n_eval, n_test=args.n_eval)
    train = data.select("train")

    start = time.perf_counter()
    model = KnnModel(train, args.device)
    rows = score_splits(
        KnnPredictor(model, config), data, args.output_dir, countries=CountryMap(train)
    )
    seconds = time.perf_counter() - start

    run_info = {
        "data": f"geoclip_{args.n_train}",
        "n_train": len(train),
        "n_val": len(data.select("val")),
        "n_test": len(data.select("test")),
        "device": model.device,
        "train_seconds": round(seconds),
        **asdict(config),
    }
    write_results(rows, args.output_dir / "results.json", run_info=run_info)
    (args.output_dir / "run_info.json").write_text(json.dumps(run_info, indent=2))
    for row in rows:
        if row.split == "val" and row.metric in ("haversine_km_median", "nll"):
            print(f"val {row.metric}: {row.value:.3f}")


if __name__ == "__main__":
    main()
