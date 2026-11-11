"""Tune how the trained flow matching network is used: steps, guidance and samples.

None of these needs a new training, so they are tuned on the final network (model.pt of the
folder --run-dir, made by train_flow_matching.py). Start from the default SamplingConfig, or from
the best_sampling.json of an earlier round (--start). For each setting in SEARCH, in order, score
the best guess on val for every candidate, keep the value with the best val median distance and
go on with that value fixed. Test is scored too but never decides.

Guidance sharpens the samples and improves the best guess, but it makes the density worse. The
density (nll and localizability) is always computed without guidance, so it is not tuned here.

Writes sampling.csv and best_sampling.json into --run-dir/sampling_tuning/.
"""

import argparse
import json
import time
from dataclasses import asdict, fields, replace
from pathlib import Path

import pandas as pd
import torch

import g07.constants as C
from g07.data.embeddings import load_embedding_set
from g07.location.model import flow_matching
from g07.location.model.flow_matching import FlowConfig, SamplingConfig

SEARCH = {
    "steps": [1, 2, 4, 8, 16, 32, 64],
    "guidance": [0.0, 0.5, 1.0, 2.0, 3.0, 4.0],
    "n_samples": [1, 4, 8, 16, 32, 64],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    default_dir = C.OUTPUT_DIR / "location" / flow_matching.NAME
    parser.add_argument("--run-dir", type=Path, default=default_dir)
    parser.add_argument("--n-eval", type=int, default=C.N_EVAL, help="val and test images scored")
    parser.add_argument("--start", type=Path, help="best_sampling.json of an earlier round")
    parser.add_argument("--device", default=None, help="cpu or cuda, default: cuda if there is one")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    # the images of the data are not used for training here, a few train rows are enough to load
    data = load_embedding_set(1000, n_val=args.n_eval, n_test=args.n_eval)
    val, test = data.select("val"), data.select("test")
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    model = flow_matching.load(args.run_dir / "model.pt")
    info = json.loads((args.run_dir / "run_info.json").read_text())
    config = FlowConfig(**{f.name: info[f.name] for f in fields(FlowConfig) if f.name in info})

    start = json.loads(args.start.read_text()) if args.start else {}
    rows, best = [], SamplingConfig(**start)
    for setting in SEARCH:
        sweep = []
        for value in SEARCH[setting]:
            sampling = replace(best, **{setting: value})
            started = time.perf_counter()
            val_scores = flow_matching.score(model, val, device, sampling, config)
            test_scores = flow_matching.score(model, test, device, sampling, config)
            row = {
                "setting": setting,
                "value": str(value),
                **{f"val_{k}": v for k, v in val_scores.items()},
                **{f"test_{k}": v for k, v in test_scores.items()},
                "seconds": round(time.perf_counter() - started),
                **asdict(sampling),
            }
            sweep.append(row)
            rows.append(row)
            print(
                f"{setting}={value}: val median {row['val_median_km']:.0f} km, "
                f"test median {row['test_median_km']:.0f} km",
                flush=True,
            )
        winner = min(sweep, key=lambda row: row["val_median_km"])
        best = replace(best, **{setting: winner[setting]})

    out = args.run_dir / "sampling_tuning"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "sampling.csv", index=False)
    (out / "best_sampling.json").write_text(json.dumps(asdict(best), indent=2))
    print(f"best sampling: {asdict(best)}")


if __name__ == "__main__":
    main()