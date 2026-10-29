"""The report is built from a run log."""

import numpy as np

from g07.interfaces import ResultRow
from g07.location.report import UNIFORM_NLL, build_report
from g07.location.runlog import log_run


def test_report_has_both_tables_and_the_plots(tmp_path):
    path = tmp_path / "runs.csv"
    for tag, n_train, median in [("small", 100, 1500.0), ("large", 5000, 800.0)]:
        rows = [
            ResultRow("knn", "test", "haversine_km_median", median, 10),
            ResultRow("vmf_mixture", "test", "haversine_km_median", median - 50, 10),
            ResultRow("vmf_mixture", "test", "nll", 0.5, 10),
        ]
        info = {"data": f"embeddings/geoclip_{tag}.npz", "n_train": n_train}
        log_run(rows, info, tmp_path, tag=tag, path=path, run_id=tag)

    for split in ("val", "test"):  # per-image errors, as saved by run_baselines
        np.save(tmp_path / f"knn_{split}_errors_km.npy", np.array([50.0, 400.0, 900.0, 3000.0]))

    out = build_report(path)  # the data set with most training images: large
    text = (out / "report.md").read_text()
    assert "geoclip_large" in text and "vmf_mixture" in text
    assert f"{UNIFORM_NLL:.3f}" in text
    assert "small" not in text.split("## Best guess")[1]  # only the chosen data set in the tables
    for name in ("nll_test.png", "median_km_vs_data.png", "error_curves.png"):
        assert (out / name).exists()
