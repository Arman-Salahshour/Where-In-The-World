"""Train the coordinate regressor on stored embeddings and score it on val and test.

    embeddings  ->  regressor.fit  ->  predictions on val and test  ->  run log

Writes into output/location/coordinate_regressor/: model.pt, history.csv (one line per epoch),
the predictions and per-image errors of val and test, results.json and run_info.json. The metric
rows are appended to the run log (runlog.py), which the report reads.

Every setting of regressor.RegressorConfig is a command line option with the tuned default.
"""

import argparse
import json
import time
from dataclasses import asdict, fields
from pathlib import Path

import pandas as pd

import g07.constants as C
from g07.data.embeddings import load_embedding_set
from g07.interfaces import write_results
from g07.location.countries import CountryMap
from g07.location.model import regressor
from g07.location.model.regressor import RegressorConfig, RegressorPredictor
from g07.location.model.scoring import score_splits
from g07.location.runlog import log_run


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    default_dir = C.OUTPUT_DIR / "location" / regressor.NAME
    parser.add_argument("--output-dir", type=Path, default=default_dir)
    parser.add_argument("--n-train", type=int, default=500_000, help="number of train images")
    parser.add_argument("--n-eval", type=int, default=C.N_EVAL, help="val and test images scored")
    parser.add_argument("--device", default=None, help="cpu or cuda, default: cuda if there is one")
    parser.add_argument("--tag", default="", help="short label of this experiment in the run log")
    parser.add_argument("--no-log", action="store_true", help="do not append to the run log")
    defaults = RegressorConfig()
    for field in fields(defaults):
        value = getattr(defaults, field.name)
        parser.add_argument(f"--{field.name.replace('_', '-')}", type=type(value), default=value)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = RegressorConfig(**{f.name: getattr(args, f.name) for f in fields(RegressorConfig)})
    data = load_embedding_set(args.n_train, n_val=args.n_eval, n_test=args.n_eval)

    start = time.perf_counter()
    model, history = regressor.fit(data.select("train"), data.select("val"), config, args.device)
    seconds = time.perf_counter() - start

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    regressor.save(model, out / "model.pt")
    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    rows = score_splits(
        RegressorPredictor(model), data, out, countries=CountryMap(data.select("train"))
    )

    best = min(history, key=lambda row: row["val_median_km"])
    run_info = {
        "data": f"geoclip_{args.n_train}",
        "n_train": len(data.select("train")),
        "n_val": len(data.select("val")),
        "n_test": len(data.select("test")),
        "device": args.device or "auto",
        "best_epoch": best["epoch"],
        "train_seconds": round(seconds),
        **asdict(config),
    }
    write_results(rows, out / "results.json", run_info=run_info)
    (out / "run_info.json").write_text(json.dumps(run_info, indent=2))
    if not args.no_log:
        print("logged as run", log_run(rows, run_info, out, tag=args.tag))
    print(f"best epoch {best['epoch']}: val median {best['val_median_km']:.0f} km")


if __name__ == "__main__":
    main()
