"""A8: human cue annotations, one row per image.

The annotator decides on the cue first (without boxes), then picks a DINO box or types one.
Columns: id, label, x0, y0, x1, y1 (original pixels, empty without a box), source
("grounding_dino", "manual" or "" for stuff labels and "none").
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import g07.constants as C
from g07.explain.cues import STUFF_LABELS, crop_box
from g07.interfaces import BOX_LABELS

ANNOTATIONS_PATH = C.OUTPUT_DIR / "explain" / "annotations.csv"

# object cues need a box; stuff cues use the segmentation; "none": no clear cue
THING_LABELS = tuple(label for label in BOX_LABELS if label not in STUFF_LABELS)
ANNOTATION_LABELS = (*THING_LABELS, *STUFF_LABELS, "none")
COLUMNS = ["id", "label", "x0", "y0", "x1", "y1", "source"]


def load_annotations(path=ANNOTATIONS_PATH):
    """Annotations so far; an empty table if the file does not exist yet."""
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS)
    return pd.read_csv(path, dtype={"id": str, "source": str}, keep_default_na=False)


def add_annotation(row, path=ANNOTATIONS_PATH):
    """Append one annotation (dict with the COLUMNS keys) and save, so a stop loses nothing."""
    if row["label"] not in ANNOTATION_LABELS:
        raise ValueError(f"unknown label {row['label']!r}, expected one of {ANNOTATION_LABELS}")
    old, new = load_annotations(path), pd.DataFrame([row], columns=COLUMNS)
    table = new if old.empty else pd.concat([old, new], ignore_index=True)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    return table


def human_region(row, stuff, width, height, size=224):
    """
    Input:
        row: one annotation
        stuff: (size, size) segment_stuff labels of the same image
        width, height: original image size
    Output:
        (size, size) bool mask of the human cue in the crop, or None ("none", box outside the
        crop, or a stuff label that the segmentation did not find)
    """
    label = row["label"]
    if label in STUFF_LABELS:
        mask = stuff == STUFF_LABELS.index(label)
        return mask if mask.any() else None
    if label == "none" or row["x0"] == "":
        return None

    xyxy = [float(row[k]) for k in ("x0", "y0", "x1", "y1")]
    box = crop_box(xyxy, width, height, size)
    if box is None:
        return None
    x0, y0, x1, y1 = box
    mask = np.zeros((size, size), dtype=bool)
    mask[int(y0) : int(np.ceil(y1)), int(x0) : int(np.ceil(x1))] = True
    return mask
