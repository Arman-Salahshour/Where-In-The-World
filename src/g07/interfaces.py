"""Shared contract between the components of the project.

Everything that crosses a component boundary uses the types in this file:

    EmbeddingSet    frozen GeoCLIP embeddings on disk (.npz)
    Prediction      what any predictor returns for one image
    ImageBoxes      text and cue boxes per image (JSON)
    ResultRow       one metric of one model on one split

Conventions
    Coordiantes are degrees, always in the order (lat, lon), lat in [-90, 90], lon in [-180, 180].
    Countries are ISO 3166-1 alpha-2 (yes... xD) codes such as "NO" or "CA".
    Box coordinates are absolute pixels of the orignal image as (x0, y0, x1, y1),
    x right y down. Clip detector outputs if larger then border use clip_box().

'examples()' returns a mini validation instance of every type.
'make' writes them to output/examples/.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

PathLike = str | Path

SPLITS = ("train", "val", "test")
# car_meta: the recording car itself (hood, roof, camera mount), a known shortcut
BOX_LABELS = (
    "text",
    "sign",
    "license_plate",
    "road_marking",
    "pole",
    "vegetation",
    "bollard",
    "car_meta",
)

_EPS = 1e-4


def _check_latlon(arr: np.ndarray) -> None:
    arr = np.asarray(arr, dtype=float).reshape(-1, 2)
    if not np.isfinite(arr).all():
        raise ValueError("coordinates must be finite")
    lat, lon = arr[:, 0], arr[:, 1]
    if lat.min() < -90 - _EPS or lat.max() > 90 + _EPS:
        raise ValueError("latitude must be in [-90, 90], order is (lat, lon)")
    if lon.min() < -180 - _EPS or lon.max() > 180 + _EPS:
        raise ValueError("longitude must be in [-180, 180], order is (lat, lon)")


def _prepare(path: PathLike) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


# 1. Embeddings
@dataclass
class EmbeddingSet:
    """Stored encoder embeddings plus labels.

    Unknown labels are NaN (lat, lon) or "" (country, split)
    """

    ids: list[str]
    embeddings: np.ndarray  # (N, D) float32
    lat: np.ndarray  # (N,) float32
    lon: np.ndarray  # (N,) float32
    country: list[str]
    split: list[str]  # "train", "val", "test" or ""

    def __post_init__(self) -> None:
        n = len(self.ids)
        self.embeddings = np.asarray(self.embeddings, dtype=np.float32)
        self.lat = np.asarray(self.lat, dtype=np.float32)
        self.lon = np.asarray(self.lon, dtype=np.float32)
        if self.embeddings.ndim != 2 or self.embeddings.shape[0] != n:
            raise ValueError("embeddings must have shape (N,D) with N = len(ids)")
        if not (len(self.lat) == len(self.lon) == len(self.country) == len(self.split) == n):
            raise ValueError("ids, lat, lon, country and split must have the same length")
        bad = sorted({s for s in self.split if s and s not in SPLITS})
        if bad:
            raise ValueError(f"unknown split names {bad}, expected and of {SPLITS}")

    def __len__(self) -> int:
        return len(self.ids)

    def select(self, split: str) -> EmbeddingSet:
        """The rows of one split, for example select("train")."""
        idx = [i for i, s in enumerate(self.split) if s == split]
        return EmbeddingSet(
            ids=[self.ids[i] for i in idx],
            embeddings=self.embeddings[idx],
            lat=self.lat[idx],
            lon=self.lon[idx],
            country=[self.country[i] for i in idx],
            split=[self.split[i] for i in idx],
        )

    def located(self) -> tuple[np.ndarray, np.ndarray]:
        """Embeddings (N, D) and (lat, lon) (N, 2) of the rows that have a location."""
        keep = np.flatnonzero(np.isfinite(self.lat) & np.isfinite(self.lon))
        return self.embeddings[keep], np.column_stack([self.lat[keep], self.lon[keep]])

    def save(self, path: PathLike) -> None:
        np.savez_compressed(
            _prepare(path),
            ids=np.array(self.ids, dtype=str),
            embeddings=self.embeddings,
            lat=self.lat,
            lon=self.lon,
            country=np.array(self.country, dtype=str),
            split=np.array(self.split, dtype=str),
        )

    @classmethod
    def load(cls, path: PathLike) -> EmbeddingSet:
        with np.load(path, allow_pickle=False) as f:
            return cls(
                ids=f["ids"].tolist(),
                embeddings=f["embeddings"],
                lat=f["lat"],
                lon=f["lon"],
                country=f["country"].tolist(),
                split=f["split"].tolist(),
            )


@dataclass
class VmfMixture:
    """A density on the sphere: a mixture of an Mises-Fisher components.

    weitght (K,) sum to 1, mus (K, 2) are the centres as (lat, lon), kappas (K,) are positive
    concentrations. The density is per coneshpaed angle (steredian, area of the unit sphere), so it
    integrates to 1 over the 4 pi steredians of the globe and a uniform denisty
    has the value 1 / (4 pi)."""

    weights: np.ndarray
    mus: np.ndarray
    kappas: np.ndarray

    def __post_init__(self) -> None:
        self.weights = np.asarray(self.weights, dtype=np.float64)
        self.mus = np.asarray(self.mus, dtype=np.float64)
        self.kappas = np.asarray(self.kappas, dtype=np.float64)
        k = len(self.weights)
        if k == 0 or self.mus.shape != (k, 2) or self.kappas.shape != (k,):
            raise ValueError("weights (K,), mus (K, 2) and kappas (K,) must match, with K >= 1")
        if (self.weights < 0).any() or not np.isclose(self.weights.sum(), 1.0, atol=1e-3):
            raise ValueError("weights mus be non-negative and sum to 1")
        if (self.kappas <= 0).any():
            raise ValueError("kappas must be positive")
        _check_latlon(self.mus)

    def to_dict(self) -> dict:
        return {
            "weights": self.weights.tolist(),
            "mus": self.mus.tolist(),
            "kappas": self.kappas.tolist(),
        }

    @classmethod
    def from_dict(cls, d: dict) -> VmfMixture:
        return cls(weights=d["weights"], mus=d["mus"], kappas=d["kappas"])


# 2. Prediction (written by every 'predictor')
@dataclass
class Prediction:
    """What a prediction says about an image. At least one of the four fields must be set.

    country_probs   probability per ISO country code, sums to 1
    point           one best guess (lat, lon)
    samples         K sampled locations, shape (K, 2), columns (lat, lon). A density over the globe
                    is represented by its samples.
    mixture         the denisty itself as a vMF mixture, needed for the NLL metric.
    """

    image_id: str
    country_probs: dict[str, float] | None = None
    point: tuple[float, float] | None = None
    samples: np.ndarray | None = None
    mixture: VmfMixture | None = None

    def __post_init__(self) -> None:
        given = (self.country_probs, self.point, self.samples, self.mixture)
        if all(g is None for g in given):
            raise ValueError("a Prediction needs country_probs, point, samples or mixture")
        if self.country_probs is not None:
            vals = np.array(list(self.country_probs.values()), dtype=float)
            if len(vals) == 0 or (vals < 0).any() or not np.isclose(vals.sum(), 1.0, atol=1e-3):
                raise ValueError("country_probs must be non-negative and sum to 1")
        if self.point is not None:
            self.point = (float(self.point[0]), float(self.point[1]))
            _check_latlon(np.array([self.point]))
        if self.samples is not None:
            self.samples = np.asarray(self.samples, dtype=np.float32)
            if self.samples.ndim != 2 or self.samples.shape[1] != 2 or len(self.samples) == 0:
                raise ValueError("samples must have shape (K, 2) with K >= 1, columns (lat, lon)")
            _check_latlon(self.samples)

    def to_dict(self) -> dict:
        return {
            "image_id": self.image_id,
            "country_probs": self.country_probs,
            "point": list(self.point) if self.point is not None else None,
            "samples": self.samples.tolist() if self.samples is not None else None,
            "mixture": self.mixture.to_dict() if self.mixture is not None else None,
        }

    @classmethod
    def from_dict(cls, d: dict) -> Prediction:
        return cls(
            image_id=d["image_id"],
            country_probs=d.get("country_probs"),
            point=tuple(d["point"]) if d.get("point") is not None else None,
            samples=(
                np.array(d["samples"], dtype=np.float32) if d.get("samples") is not None else None
            ),
            mixture=VmfMixture.from_dict(d["mixture"]) if d.get("mixture") is not None else None,
        )


class Predictor(Protocol):
    """Anything that turns embeddings into predictions.

    Heads work on stored embeddings. Images that were changed (masked, perturbed) are embedded first
    and then passed in, so a predictor never needs to know about pixels.
    """

    name: str

    def predict(self, embeddings: np.ndarray, image_ids: Sequence[str]) -> list[Prediction]:
        pass


def save_predictions(preds: Sequence[Prediction], path: PathLike) -> None:
    _prepare(path).write_text(json.dumps([p.to_dict() for p in preds]))


def load_predictions(path: PathLike) -> list[Prediction]:
    return [Prediction.from_dict(d) for d in json.loads(Path(path).read_text())]


# 3. Boxes for text and cues
def clip_box(xyxy: Sequence[float], width: int, height: int) -> tuple[float, float, float, float]:
    """Clip a detector box to the image so it passes validation."""
    x0, y0, x1, y1 = (float(v) for v in xyxy)
    return (
        min(max(x0, 0.0), width),
        min(max(y0, 0.0), height),
        min(max(x1, 0.0), width),
        min(max(y1, 0.0), height),
    )


@dataclass
class Box:
    xyxy: tuple[float, float, float, float]
    label: str  # one of BOX_LABELS
    score: float  # confidence in [0, 1]
    source: str = ""  # for example "grounding_dino" or "manual"

    def __post_init__(self) -> None:
        self.xyxy = tuple(float(v) for v in self.xyxy)
        if len(self.xyxy) != 4:
            raise ValueError("xyxy needs four numbers")
        if self.label not in BOX_LABELS:
            raise ValueError(f"unknown box label {self.label!r}, expected one of {BOX_LABELS}")
        if not 0.0 <= self.score <= 1.0:
            raise ValueError("score must be in [0, 1]")


@dataclass
class ImageBoxes:
    image_id: str
    width: int
    height: int
    boxes: list[Box] = field(default_factory=list)

    def __post_init__(self) -> None:
        for b in self.boxes:
            x0, y0, x1, y1 = b.xyxy
            if not (0 <= x0 < x1 <= self.width and 0 <= y0 < y1 <= self.height):
                raise ValueError(
                    f"box {b.xyxy} is empty or outside the {self.width}x{self.height} image"
                )

    def to_dict(self) -> dict:
        return {
            "image_id": self.image_id,
            "width": self.width,
            "height": self.height,
            "boxes": [{**asdict(b), "xyxy": list(b.xyxy)} for b in self.boxes],
        }

    @classmethod
    def from_dict(cls, d: dict) -> ImageBoxes:
        return cls(
            image_id=d["image_id"],
            width=int(d["width"]),
            height=int(d["height"]),
            boxes=[Box(**b) for b in d["boxes"]],
        )


def save_boxes(items: Sequence[ImageBoxes], path: PathLike) -> None:
    _prepare(path).write_text(json.dumps([i.to_dict() for i in items], indent=1))


def load_boxes(path: PathLike) -> list[ImageBoxes]:
    return [ImageBoxes.from_dict(d) for d in json.loads(Path(path).read_text())]


# 4. Results
@dataclass
class ResultRow:
    """One number. Metric names are free text, the agreed ones are haversine_km_mean,
    haversine_km_median, country_acc, nll, geoscore_mean and ece.
    Splits are "val", "test" or a variant of it such as
    "test_text_masked" or "test_random_masked".
    """

    model: str  # for example "shared_classifier" or "knn"
    split: str
    metric: str
    value: float
    n: int  # number of images behind the value
    notes: str = ""

    def __post_init__(self) -> None:
        self.value = float(self.value)
        if not np.isfinite(self.value):
            raise ValueError("value must be finite, leave out rows that are not computed yet")


def write_results(rows: Sequence[ResultRow], path: PathLike, run_info: dict | None = None) -> None:
    """Writes {"run": {...}, "rows": [...]}. r
    un_info is free text for example -> seed, date or git commit.
    """
    payload = {"run": run_info or {}, "rows": [asdict(r) for r in rows]}
    _prepare(path).write_text(json.dumps(payload, indent=1))


def read_results(path: PathLike) -> tuple[dict, list[ResultRow]]:
    payload = json.loads(Path(path).read_text())
    return payload["run"], [ResultRow(**r) for r in payload["rows"]]


# Dev example
def examples() -> dict:
    """One tiny valid instance of every type. Values are made up."""
    rng = np.random.default_rng(0)
    emb = EmbeddingSet(
        ids=["img0", "img1", "img2", "img3"],
        embeddings=rng.normal(size=(4, 8)),
        lat=[59.9, 45.4, 48.9, 35.7],
        lon=[10.7, -75.7, 2.3, 139.7],
        country=["NO", "CA", "FR", "JP"],
        split=["train", "train", "val", "test"],
    )
    preds = [
        Prediction(
            "img3",
            country_probs={"JP": 0.8, "KR": 0.2},
            point=(35.7, 139.7),
            samples=[[35.6, 139.6], [36.0, 140.1], [34.7, 135.5]],
        ),
        Prediction("img2", point=(48.8, 2.4)),
    ]
    boxes = [
        ImageBoxes(
            "img3",
            width=512,
            height=384,
            boxes=[
                Box((40, 60, 180, 110), "text", 0.91, source="manual"),
                Box((300, 200, 360, 330), "pole", 0.55, source="manual"),
            ],
        ),
        ImageBoxes("img2", width=512, height=384, boxes=[]),
    ]
    rows = [
        ResultRow("shared_classifier", "test", "country_acc", 0.25, n=4, notes="dummy"),
        ResultRow("knn", "test", "haversine_km_median", 120.0, n=4, notes="dummy"),
    ]
    return {"embeddings": emb, "predictions": preds, "boxes": boxes, "rows": rows}
