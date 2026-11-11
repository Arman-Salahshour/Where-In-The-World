"""The data study of one model: how the scores change with the number of train images.

    collect   one table with a row per train size, from the runs in <model folder>/data_study/
    write     the same table as <model folder>/data_study.csv

Every run of the study is a training run with its own folder size_<n> (submit_data_study.sh)
that holds a results.json. Columns: n_train, best_epoch and train_seconds (only when the run has
them, a kNN has no epochs) and one column <split>_<metric> for every metric, for example
test_haversine_km_median.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def collect(model_dir: str | Path) -> pd.DataFrame:
    rows = []
    for path in Path(model_dir).glob("data_study/size_*/results.json"):
        result = json.loads(path.read_text())
        run = result["run"]
        row = {"n_train": run["n_train"]}
        row.update({k: run[k] for k in ("best_epoch", "train_seconds") if k in run})
        row.update({f"{r['split']}_{r['metric']}": r["value"] for r in result["rows"]})
        rows.append(row)
    if not rows:
        raise FileNotFoundError(f"no data_study/size_*/results.json in {model_dir}")
    return pd.DataFrame(rows).sort_values("n_train").reset_index(drop=True)


def write(model_dir: str | Path) -> pd.DataFrame:
    table = collect(model_dir)
    table.to_csv(Path(model_dir) / "data_study.csv", index=False)
    return table
