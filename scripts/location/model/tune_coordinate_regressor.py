"""Tune the coordinate regressor one setting at a time.

Start from the default RegressorConfig. For each setting in SEARCH, in order, train one network
per candidate value, keep the value with the best val median, and go on to the next setting with
that value fixed. Every run is also scored on test, but test never decides anything. It is
written down so that the notebook can check that the val ranking holds on test.

Writes tuning.csv (one line per run) and best_config.json into
output/location/coordinate_regressor/tuning/.
"""

import argparse
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import pandas as pd

import g07.constants as C
from g07.data.embeddings import load_embedding_set
from g07.location.model import coordinate_regressor
from g07.location.model.coordinate_regressor import RegressorConfig

#
# SEARCH = {
#    "depth": [0, 1, 2, 3, 4],
#    "width": [256, 512, 1024, 2048],
#    "loss_power": [1.0, 1.5, 2.0],
#    "lr": [3e-4, 1e-3, 3e-3],
#    "dropout": [0.0, 0.1, 0.2, 0.3],
#    "weight_decay": [1e-3, 1e-2, 1e-1],
#    "batch_size": [256, 512, 1024, 2048],
#    "epochs": [20, 40, 80],
# }
#

SEARCH = {
    "depth": [4, 5, 6],
    "width": [2048, 4096],
    "lr": [3e-3, 1e-2],
    "epochs": [80, 160],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    default_dir = C.OUTPUT_DIR / "location" / coordinate_regressor.NAME / "tuning"
    parser.add_argument("--output-dir", type=Path, default=default_dir)
    parser.add_argument("--n-train", type=int, default=500_000, help="number of train images")
    parser.add_argument("--n-eval", type=int, default=C.N_EVAL, help="val and test images scored")
    parser.add_argument("--start", type=Path, help="best_config.json of an earlier round")
    parser.add_argument(
        "--settings",
        nargs="+",
        choices=list(SEARCH),
        default=list(SEARCH),
        help="settings to sweep",
    )
    parser.add_argument("--device", default=None, help="cpu or cuda, default: cuda if there is one")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = load_embedding_set(args.n_train, n_val=args.n_eval, n_test=args.n_eval)
    train, val, test = data.select("train"), data.select("val"), data.select("test")

    start = json.loads(args.start.read_text()) if args.start else {}
    rows, best = [], RegressorConfig(**start)
    best_median = None
    for setting, values in ((name, SEARCH[name]) for name in args.settings):
        sweep = []
        for value in values:
            config = replace(best, **{setting: value})
            start = time.perf_counter()
            model, history = coordinate_regressor.fit(train, val, config, args.device)
            seconds = time.perf_counter() - start
            val_scores = min(history, key=lambda row: row["val_median_km"])
            test_scores = coordinate_regressor.score(model, test)
            row = {
                "setting": setting,
                "value": str(value),
                "best_epoch": val_scores["epoch"],
                "val_median_km": val_scores["val_median_km"],
                "val_mean_km": val_scores["val_mean_km"],
                "val_geoscore": val_scores["val_geoscore"],
                **{f"test_{k}": v for k, v in test_scores.items()},
                "seconds": round(seconds),
                **asdict(config),
            }
            sweep.append(row)
            rows.append(row)
            print(
                f"{setting}={value}: val {row['val_median_km']:.0f} km, "
                f"test {row['test_median_km']:.0f} km, {seconds:.0f} s",
                flush=True,
            )
        winner = min(sweep, key=lambda row: row["val_median_km"])
        best = replace(best, **{setting: winner[setting]})
        best_median = winner["val_median_km"]

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "tuning.csv", index=False)
    (out / "best_config.json").write_text(json.dumps(asdict(best), indent=2))
    print(f"best config (val median {best_median:.0f} km): {asdict(best)}")


if __name__ == "__main__":
    main()
