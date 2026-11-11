"""Train the flow matching model on stored embeddings and score it on val and test.

    embeddings  ->  flow_matching.fit  ->  samples, density and best guesses on val and test

Writes into output/location/flow_matching/: model.pt, history.csv (one line per epoch), the
predictions and per-image errors, nll and localizability of val and test, results.json and
run_info.json. The runs of the data study (submit_data_study.sh) use --output-dir for their own
folder.

Every setting of flow_matching.FlowConfig (training) and flow_matching.SamplingConfig (using the
trained network) is a command line option with its default.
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
from g07.location.model import flow_matching
from g07.location.model.flow_matching import FlowConfig, FlowPredictor, SamplingConfig
from g07.location.model.scoring import score_splits


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    default_dir = C.OUTPUT_DIR / "location" / flow_matching.NAME
    parser.add_argument("--output-dir", type=Path, default=default_dir)
    parser.add_argument(
        "--n-train", type=int, default=C.TRAIN_SIZES[-1], help="number of train images"
    )
    parser.add_argument("--n-eval", type=int, default=C.N_EVAL, help="val and test images scored")
    parser.add_argument("--device", default=None, help="cpu or cuda, default: cuda if there is one")
    for defaults in (FlowConfig(), SamplingConfig()):
        for field in fields(defaults):
            value = getattr(defaults, field.name)
            name = f"--{field.name.replace('_', '-')}"
            parser.add_argument(name, type=type(value), default=value)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = FlowConfig(**{f.name: getattr(args, f.name) for f in fields(FlowConfig)})
    sampling = SamplingConfig(**{f.name: getattr(args, f.name) for f in fields(SamplingConfig)})
    data = load_embedding_set(args.n_train, n_val=args.n_eval, n_test=args.n_eval)

    start = time.perf_counter()
    model, history = flow_matching.fit(
        data.select("train"), data.select("val"), config, args.device
    )
    seconds = time.perf_counter() - start

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    flow_matching.save(model, out / "model.pt")
    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    predictor = FlowPredictor(model, config, sampling, device=args.device)
    rows = score_splits(predictor, data, out, countries=CountryMap(data.select("train")))

    last = history[-1]
    run_info = {
        "data": f"geoclip_{args.n_train}",
        "n_train": len(data.select("train")),
        "n_val": len(data.select("val")),
        "n_test": len(data.select("test")),
        "device": args.device or "auto",
        "train_seconds": round(seconds),
        **asdict(config),
        **asdict(sampling),
    }
    write_results(rows, out / "results.json", run_info=run_info)
    (out / "run_info.json").write_text(json.dumps(run_info, indent=2))
    print(f"after {last['epoch']} epochs: val loss {last['val_loss']:.3f}, ", end="")
    print(f"val median {last['val_median_km']:.0f} km")


if __name__ == "__main__":
    main()
