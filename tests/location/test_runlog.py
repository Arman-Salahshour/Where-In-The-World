"""The run log appends runs and keeps them apart."""

import json

import pandas as pd

from g07.interfaces import ResultRow
from g07.location.runlog import log_run


def test_log_run_appends_and_keeps_the_runs_apart(tmp_path):
    path = tmp_path / "location" / "runs.csv"
    rows = [
        ResultRow("A_vmf", "test", "nll", -0.8, 10),
        ResultRow("A_vmf", "test", "haversine_km_median", 770.0, 10),
    ]
    info = {"data": "output/embeddings/geoclip_510k.npz", "n_train": 480, "lr": 0.005}

    log_run(rows, info, tmp_path, tag="first", path=path, run_id="r1")
    log_run(rows[:1], {**info, "lr": 0.001}, tmp_path, tag="second", path=path, run_id="r2")

    log = pd.read_csv(path)
    assert list(log.groupby("run_id").size()) == [2, 1]
    assert set(log.data) == {"geoclip_510k"}
    first = log[log.run_id == "r1"]
    assert json.loads(first.config.iloc[0])["lr"] == 0.005
    assert json.loads(log[log.run_id == "r2"].config.iloc[0])["lr"] == 0.001
