"""Run log for the location models (issue J8): one line per metric and run in one csv file.

Every training run appends its result rows together with what is needed to compare runs later:
a run id, the git commit, the data it used, the number of training images and all settings.
The report (scripts/location_report.py) reads only this file.
"""

from __future__ import annotations

import csv
import json
import subprocess
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

import g07.constants as C
from g07.interfaces import ResultRow

RUNS_PATH = C.OUTPUT_DIR / "location" / "runs.csv"
COLUMNS = [
    "run_id",
    "tag",
    "commit",
    "data",
    "n_train",
    "model",
    "split",
    "metric",
    "value",
    "n",
    "out_dir",
    "config",
]


def git_state() -> str:
    """Short commit hash, with '+dirty' if there are uncommitted changes. 'unknown' without git."""
    try:
        run = dict(cwd=C.ROOT, capture_output=True, text=True, check=True)
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], **run).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], **run).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return commit + ("+dirty" if dirty else "")


def log_run(
    rows: Sequence[ResultRow],
    run_info: dict,
    out_dir: str | Path,
    tag: str = "",
    path: str | Path = RUNS_PATH,
    run_id: str | None = None,
) -> str:
    """Append the rows of one run to the run log and return the run id.
    tag is a short label for the experiment, for example 'wide_head'."""
    run_id = run_id or datetime.now().strftime("%Y%m%d-%H%M%S")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists()
    common = {
        "run_id": run_id,
        "tag": tag,
        "commit": git_state(),
        "data": Path(str(run_info.get("data", ""))).stem,
        "n_train": run_info.get("n_train", ""),
        "out_dir": str(out_dir),
        "config": json.dumps(run_info, sort_keys=True, default=str),
    }
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        if is_new:
            writer.writeheader()
        for row in rows:
            writer.writerow(
                common
                | {
                    "model": row.model,
                    "split": row.split,
                    "metric": row.metric,
                    "value": row.value,
                    "n": row.n,
                }
            )
    return run_id
