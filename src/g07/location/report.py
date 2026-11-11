"""Report for the location models: tables and plots from the run log.

Reads only output/location/runs.csv (see runlog.py) and writes into output/location/report/:
  report.md              the two tables
  nll_test.png           density quality: NLL of every density model against the uniform density
  median_km_vs_data.png  typical error against the number of training images
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")  # a script never shows plots

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from g07.location.runlog import RUNS_PATH  # noqa: E402

UNIFORM_NLL = float(np.log(4 * np.pi))  # NLL of a model that knows nothing: 2.531
ORDER = ["coordinate_regressor", "knn", "vmf_mixture", "flow_matching"]


def load_log(path: str | Path = RUNS_PATH) -> pd.DataFrame:
    log = pd.read_csv(path)
    log["n_train"] = pd.to_numeric(log["n_train"], errors="coerce")
    return log


def choose_data(log: pd.DataFrame, data: str | None = None) -> str:
    """The data set to report on: the given one, else the one with most training images."""
    if data:
        return data
    return log.groupby("data")["n_train"].max().idxmax()


def _sorted(table: pd.DataFrame) -> pd.DataFrame:
    rank = [
        ORDER.index(m) if m in ORDER else len(ORDER) for m in table.index.get_level_values("model")
    ]
    return table.iloc[np.argsort(rank, kind="stable")]


def make_tables(log: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Table 1: accuracy of the best guess. Table 2: quality of the density (NLL).
    One row per run and model."""
    wide = log.pivot_table(
        index=["tag", "model"], columns=["split", "metric"], values="value", aggfunc="last"
    )

    def pick(columns: list[tuple[str, str]], names: list[str]) -> pd.DataFrame:
        have = [c for c in columns if c in wide.columns]
        part = wide[have].copy()
        part.columns = [names[columns.index(c)] for c in have]
        return part.dropna(how="all")

    point = pick(
        [
            ("test", "country_acc"),
            ("test", "haversine_km_median"),
            ("test", "haversine_km_mean"),
            ("test", "geoscore_mean"),
            ("val", "country_acc"),
            ("val", "haversine_km_median"),
        ],
        ["test country acc", "test median km", "test mean km", "val country acc", "val median km"],
    )
    density = pick([("test", "nll"), ("val", "nll")], ["test NLL", "val NLL"])
    if "test NLL" in density:
        density["test gain over uniform"] = UNIFORM_NLL - density["test NLL"]
    return _sorted(point), _sorted(density)


def to_markdown(table: pd.DataFrame, digits: dict[str, int] | None = None) -> str:
    """A small markdown table."""
    shown = table.reset_index()
    digits = digits or {}
    lines = ["| " + " | ".join(map(str, shown.columns)) + " |"]
    lines.append("|" + "---|" * len(shown.columns))
    for _, row in shown.iterrows():
        cells = []
        for name, value in row.items():
            if isinstance(value, float):
                places = digits.get(name, 0 if "km" in str(name) else 3)
                cells.append("" if np.isnan(value) else f"{value:.{places}f}")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def plot_nll(density: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 0.6 * max(len(density), 2) + 1.5))
    if "test NLL" in density and len(density):
        labels = [f"{m} ({t})" for t, m in density.index]
        ax.barh(labels, density["test NLL"], color="tab:blue")
    ax.axvline(UNIFORM_NLL, color="tab:red", linestyle="--", label=f"uniform ({UNIFORM_NLL:.2f})")
    ax.set_xlabel("test NLL in nats per steradian (lower is better)")
    ax.invert_yaxis()
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_median_vs_data(log: pd.DataFrame, path: Path) -> None:
    """Typical error (median km, test) of the models that give a point, against the data size."""
    part = log[(log["split"] == "test") & (log["metric"] == "haversine_km_median")]
    part = part.drop_duplicates(["data", "model"], keep="last")  # newest run per data set
    fig, ax = plt.subplots(figsize=(6, 4))
    for model in [m for m in ORDER if m in set(part["model"])]:
        one = part[part["model"] == model].sort_values("n_train")
        ax.plot(one["n_train"], one["value"], marker="o", label=model)
    ax.set_xscale("log")
    ax.set_xlabel("training images")
    ax.set_ylabel("test median error (km)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_error_curves(selected: pd.DataFrame, path: Path) -> bool:
    """Share of images with an error below x km, for the newest run of every model.
    Reads the per-image errors that the model scripts save next to its results. Returns False if
    no run has them."""
    newest = selected.drop_duplicates("model", keep="last")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    found = False
    for ax, split in zip(axes, ("val", "test"), strict=True):
        for _, run in newest.iterrows():
            file = Path(run["out_dir"]) / f"{run['model']}_{split}_errors_km.npy"
            if not file.exists():
                continue
            errors = np.sort(np.load(file))
            ax.plot(errors, np.arange(1, len(errors) + 1) / len(errors), label=run["model"])
            found = True
        ax.axhline(0.5, color="gray", linestyle=":", linewidth=1)
        ax.set_xscale("log")
        ax.set_xlabel("error in km")
        ax.set_title(split)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("share of images with error below x")
    if found:
        axes[0].legend()
        fig.tight_layout()
        fig.savefig(path, dpi=140)
    plt.close(fig)
    return found


def build_report(
    runs_path: str | Path = RUNS_PATH, out_dir: str | Path | None = None, data: str | None = None
) -> Path:
    """Write the report for one data set and return the folder."""
    runs_path = Path(runs_path)
    out_dir = Path(out_dir) if out_dir else runs_path.parent / "report"
    out_dir.mkdir(parents=True, exist_ok=True)

    log = load_log(runs_path)
    data = choose_data(log, data)
    selected = log[log["data"] == data]
    point, density = make_tables(selected)

    text = [
        f"# Location models on `{data}`",
        f"Training images: {int(selected['n_train'].max())}",
        "",
        "## Best guess: how far off is the typical image?",
        "",
        to_markdown(point),
        "",
        "## Density: how much probability sits on the true place? (lower NLL is better)",
        "",
        f"Uniform density on the globe: NLL = {UNIFORM_NLL:.3f}",
        "",
        to_markdown(density),
    ]
    (out_dir / "report.md").write_text("\n".join(text) + "\n")
    plot_nll(density, out_dir / "nll_test.png")
    plot_median_vs_data(log, out_dir / "median_km_vs_data.png")
    plot_error_curves(selected, out_dir / "error_curves.png")
    return out_dir
