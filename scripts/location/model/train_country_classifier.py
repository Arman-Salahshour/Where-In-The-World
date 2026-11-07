"""Train the country classifier on stored embeddings and score it on val and test.

    embeddings  ->  country_classifier.fit  ->  probabilities on val and test  ->  run log

Writes into output/location/country_classifier/: model.pt, history.csv (one line per epoch),
the predictions and per-image errors of val and test, results.json and run_info.json. The metric
rows are appended to the run log (runlog.py), which the report reads.

Every setting of country_classifier.ClassifierConfig is a command line option, the default is
the tuned value.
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
from g07.location.model import country_classifier
from g07.location.model.country_classifier import ClassifierConfig, ClassifierPredictor
from g07.location.model.scoring import score_splits
from g07.location.runlog import log_run


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    default_dir = C.OUTPUT_DIR / "location" / country_classifier.NAME
    parser.add_argument("--output-dir", type=Path, default=default_dir)
    parser.add_argument("--n-train", type=int, default=500_000, help="number of train images")
    parser.add_argument("--n-eval", type=int, default=C.N_EVAL, help="val and test images scored")
    parser.add_argument("--device", default=None, help="cpu or cuda, default: cuda if there is one")
    parser.add_argument("--tag", default="", help="short label of this experiment in the run log")
    parser.add_argument("--no-log", action="store_true", help="do not append to the run log")
    defaults = ClassifierConfig()
    for field in fields(defaults):
        value = getattr(defaults, field.name)
        parser.add_argument(f"--{field.name.replace('_', '-')}", type=type(value), default=value)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = ClassifierConfig(**{f.name: getattr(args, f.name) for f in fields(ClassifierConfig)})
    data = load_embedding_set(args.n_train, n_val=args.n_eval, n_test=args.n_eval)

    start = time.perf_counter()
    model, history = country_classifier.fit(
        data.select("train"), data.select("val"), config, args.device
    )
    seconds = time.perf_counter() - start

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    country_classifier.save(model, out / "model.pt")
    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    rows = score_splits(
        ClassifierPredictor(model), data, out, countries=CountryMap(data.select("train"))
    )

    best = max(history, key=lambda row: row["val_accuracy"])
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
    print(f"best epoch {best['epoch']}: val accuracy {best['val_accuracy']:.3f}")


if __name__ == "__main__":
    main()
