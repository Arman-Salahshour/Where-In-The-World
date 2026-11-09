import json

from g07.location.model import data_study


def fake_run(model_dir, n, median, run_extra=None):
    folder = model_dir / "data_study" / f"size_{n}"
    folder.mkdir(parents=True)
    result = {
        "run": {
            "n_train": n,
            "train_seconds": 10,
            **({"best_epoch": 3} if run_extra is None else run_extra),
        },
        "rows": [{"split": "test", "metric": "haversine_km_median", "value": median}],
    }
    (folder / "results.json").write_text(json.dumps(result))


def test_the_runs_of_the_study_become_one_table_sorted_by_size(tmp_path):
    fake_run(tmp_path, 1000, 900.0)
    fake_run(tmp_path, 100, 1500.0)
    table = data_study.write(tmp_path)
    assert list(table["n_train"]) == [100, 1000]
    assert list(table["test_haversine_km_median"]) == [1500.0, 900.0]
    assert (tmp_path / "data_study.csv").exists()


def test_a_model_without_epochs_has_no_epoch_column(tmp_path):
    fake_run(tmp_path, 100, 1500.0, run_extra={})
    table = data_study.write(tmp_path)
    assert "best_epoch" not in table.columns
    assert list(table["train_seconds"]) == [10]
