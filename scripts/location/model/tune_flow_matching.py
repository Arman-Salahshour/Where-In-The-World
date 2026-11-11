"""Tune the training of the flow matching model one setting at a time.

Start from the default FlowConfig, or from the best_config.json of an earlier round (--start).
For each setting in SEARCH, in order (or only those given with --settings, with the candidate
values of --grid instead of those of SEARCH), train one network per candidate value, keep the
value with the best val median distance of the best guess, and go on to the next setting with
that value fixed. Every run is also scored on test, but test never decides anything. It is
written down so that the notebook can check that the val ranking holds on test.

The NLL of a run comes from the first --density-images images of val and of test only, because the
density integral is slow. It is written down but does not decide.

How the trained network is used (guidance, steps, samples) needs no training. It is tuned on the
final network with tune_flow_sampling.py.

Writes tuning.csv (one line per run) and best_config.json into --output-dir, by default
output/location/flow_matching/tuning/. Use another directory for a second round.
"""

import argparse
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import pandas as pd
import torch

import g07.constants as C
from g07.data.embeddings import load_embedding_set
from g07.location.model import flow_matching
from g07.location.model.flow_matching import FlowConfig

SEARCH = {
    "lr": [2e-4, 4e-4, 8e-4, 1.6e-3],
    "weight_decay": [1e-2, 5e-2, 1e-1],
    # beta is the schedule: the paper has 7 in the text and 3 in the appendix
    "beta": [1.0, 2.0, 3.0, 5.0, 7.0, 9.0],
    "condition_dropout": [0.0, 0.1, 0.2],
    "batch_size": [512, 1024, 2048],
    "depth": [4, 8, 12, 16],
    "width": [256, 512, 768, 1024],
    "epochs": [20, 40, 80, 160, 320],
    "ema": [0.99, 0.999],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    default_dir = C.OUTPUT_DIR / "location" / flow_matching.NAME / "tuning"
    parser.add_argument("--output-dir", type=Path, default=default_dir)
    parser.add_argument("--n-train", type=int, default=500_000, help="number of train images")
    parser.add_argument("--n-eval", type=int, default=C.N_EVAL, help="val and test images scored")
    parser.add_argument(
        "--density-images", type=int, default=2000, help="images per split for the NLL"
    )
    parser.add_argument("--start", type=Path, help="best_config.json of an earlier round")
    parser.add_argument(
        "--grid",
        nargs="+",
        default=[],
        metavar="SETTING=V1,V2",
        help="candidate values instead of those of SEARCH, for example beta=1,2,3 epochs=80,160",
    )
    parser.add_argument(
        "--settings",
        nargs="+",
        choices=list(SEARCH),
        default=list(SEARCH),
        help="settings to sweep",
    )
    parser.add_argument("--device", default=None, help="cpu or cuda, default: cuda if there is one")
    return parser.parse_args()


def parse_grid(items: list[str]) -> dict[str, list]:
    """The candidate values from --grid, as the type of the setting."""
    defaults, grid = FlowConfig(), {}
    for item in items:
        name, _, values = item.partition("=")
        if name not in SEARCH or not values:
            raise SystemExit(f"--grid needs SETTING=V1,V2 with a setting of {list(SEARCH)}")
        kind = type(getattr(defaults, name))
        grid[name] = [kind(value) for value in values.split(",")]
    return grid


def main() -> None:
    args = parse_args()
    search = {**SEARCH, **parse_grid(args.grid)}
    data = load_embedding_set(args.n_train, n_val=args.n_eval, n_test=args.n_eval)
    train, val, test = data.select("train"), data.select("val"), data.select("test")
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    start = json.loads(args.start.read_text()) if args.start else {}
    rows, best = [], FlowConfig(**start)
    best_median = None
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    for setting in args.settings:
        sweep = []
        for value in search[setting]:
            config = replace(best, **{setting: value})
            started = time.perf_counter()
            model, history = flow_matching.fit(train, val, config, device)
            seconds = time.perf_counter() - started
            val_scores = flow_matching.score(
                model, val, device, config=config, density_images=args.density_images
            )
            test_scores = flow_matching.score(
                model, test, device, config=config, density_images=args.density_images
            )
            row = {
                "setting": setting,
                "value": str(value),
                "val_loss": history[-1]["val_loss"],
                **{f"val_{k}": v for k, v in val_scores.items()},
                **{f"test_{k}": v for k, v in test_scores.items()},
                "seconds": round(seconds),
                **asdict(config),
            }
            sweep.append(row)
            rows.append(row)
            print(
                f"{setting}={value}: val median {row['val_median_km']:.0f} km, "
                f"val NLL {row['val_nll']:.3f}, test median {row['test_median_km']:.0f} km, "
                f"test NLL {row['test_nll']:.3f}, "
                f"{seconds:.0f} s",
                flush=True,
            )
            pd.DataFrame(rows).to_csv(out / "tuning.csv", index=False)  # kept if the job stops
        winner = min(sweep, key=lambda row: row["val_median_km"])
        best = replace(best, **{setting: winner[setting]})
        best_median = winner["val_median_km"]
        (out / "best_config.json").write_text(json.dumps(asdict(best), indent=2))

    print(f"best config (val median {best_median:.0f} km): {asdict(best)}")


if __name__ == "__main__":
    main()
