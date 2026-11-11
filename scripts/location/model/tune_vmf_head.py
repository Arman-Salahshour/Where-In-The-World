"""Tune the vMF head one setting at a time.

Start from the default VmfConfig, or from the best_config.json of an earlier round (--start).
For each setting in SEARCH, in order (or only those given with --settings), train one network
per candidate value, keep the value with the best val NLL, and go on to the next setting with
that value fixed. Every run is also scored on test, but test never decides anything. It is
written down so that the notebook can check that the val ranking holds on test.

Writes tuning.csv (one line per run) and best_config.json into --output-dir, by default
output/location/vmf_head/tuning/. Use another directory for a second round.
"""

import argparse
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import pandas as pd

import g07.constants as C
from g07.data.embeddings import load_embedding_set
from g07.location.model import vmf_head
from g07.location.model.vmf_head import VmfConfig

SEARCH = {
    "k": [1, 3, 5, 10, 20],
    "depth": [1, 2, 3, 4, 6],
    "width": [256, 512, 1024, 2048, 4096],
    "kappa_max": [1e3, 3e3, 1e4, 3e4, 1e5],
    "lr": [3e-4, 1e-3, 3e-3, 1e-2],
    "dropout": [0.0, 0.1, 0.2, 0.3],
    "weight_decay": [1e-3, 1e-2, 1e-1],
    "batch_size": [256, 512, 1024, 2048],
    "epochs": [20, 40, 80],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    default_dir = C.OUTPUT_DIR / "location" / vmf_head.NAME / "tuning"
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
    rows, best = [], VmfConfig(**start)
    best_nll = None
    for setting in args.settings:
        sweep = []
        for value in SEARCH[setting]:
            config = replace(best, **{setting: value})
            started = time.perf_counter()
            model, history = vmf_head.fit(train, val, config, args.device)
            seconds = time.perf_counter() - started
            val_scores = min(history, key=lambda row: row["val_nll"])
            test_scores = vmf_head.score(model, test)
            row = {
                "setting": setting,
                "value": str(value),
                "best_epoch": val_scores["epoch"],
                **{k: v for k, v in val_scores.items() if k.startswith("val_")},
                **{f"test_{k}": v for k, v in test_scores.items()},
                "seconds": round(seconds),
                **asdict(config),
            }
            sweep.append(row)
            rows.append(row)
            print(
                f"{setting}={value}: val NLL {row['val_nll']:.3f}, "
                f"test NLL {row['test_nll']:.3f}, {seconds:.0f} s",
                flush=True,
            )
        winner = min(sweep, key=lambda row: row["val_nll"])
        best = replace(best, **{setting: winner[setting]})
        best_nll = winner["val_nll"]

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "tuning.csv", index=False)
    (out / "best_config.json").write_text(json.dumps(asdict(best), indent=2))
    print(f"best config (val NLL {best_nll:.3f}): {asdict(best)}")


if __name__ == "__main__":
    main()
