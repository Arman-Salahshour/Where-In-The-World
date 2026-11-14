"""Precompute everything the "Beat the Model" game shows. The app only reads the output.

    .venv/bin/python demo/precompute/build_data.py --limit 2   # quick test with 2 images
    .venv/bin/python demo/precompute/build_data.py             # all images of the pool

Output in demo/data/ (not in git):
    images/<id>.jpg   the photo, cut to the centre square the model sees (GeoCLIP takes 224x224)
    hills/<id>.png    the model's density as hills, transparent, world extent EXTENT
    zoom/<id>.png     the same hills zoomed in on the model's answer, extent in rounds.json
    heat/<id>.png     Shapley heatmap, transparent, same size as the photo
    preview/<id>.png  a check picture for us, the app does not use it
    rounds.json       one entry per image, see `entry` below
    _cache/           the slow results per image (samples, Shapley values, DINO boxes)

The slow parts (2000 flow samples, Shapley values, DINO boxes) are cached per image, so a
second run only redraws the pictures. --force computes everything again.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no window, only files
import hills  # noqa: E402  (demo/precompute/hills.py, next to this script)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402
from scipy import ndimage  # noqa: E402

import g07.constants as C  # noqa: E402
from g07.data.osv5m import image_by_id  # noqa: E402
from g07.interfaces import Prediction  # noqa: E402
from g07.location import sphere, vmf  # noqa: E402
from g07.location.metrics import geoscore  # noqa: E402
from g07.location.viz import showcase_map, static_map, style  # noqa: E402

DEMO = Path(__file__).resolve().parents[1]
RUN = C.OUTPUT_DIR / "location" / "flow_matching"
SELECTION = RUN / "demo_selection.csv"  # the game images, picked in notebook 12

EXTENT = [-180.0, 180.0, -58.0, 92.0]  # lon_min, lon_max, lat_min, lat_max of every hills PNG
HILLS_PX = (2400, 1000)  # width, height: 360 x 150 degrees, so one pixel is 0.15 degrees
ZOOM_DECADES = 2.0  # the zoom window holds the hills down to 1/100 of their peak
ZOOM_FACTOR = 4.0  # the zoom window is this many times as wide as the hills (room for context)
ZOOM_MIN_LON = 50.0  # and at least this many degrees wide
ZOOM_LIFT = 0.3  # zoomed hills rise by this share of the window height
MAX_WIDTH = 1280  # photos wider than this are made smaller

N_SAMPLES = 2000  # flow samples per image; the best guess is their medoid
SEED = 0
EASY_KM, HARD_KM = (
    100.0,
    500.0,
)  # difficulty buckets of notebook 12: easy < 100 <= medium < 500 <= hard

# Countries of the pool (ISO code -> name). Unknown codes are shown as the code.
COUNTRY_NAMES = {
    "AU": "Australia",
    "BF": "Burkina Faso",
    "BQ": "Caribbean Netherlands",
    "BR": "Brazil",
    "CA": "Canada",
    "CL": "Chile",
    "CN": "China",
    "CO": "Colombia",
    "CU": "Cuba",
    "ES": "Spain",
    "ET": "Ethiopia",
    "GB": "United Kingdom",
    "GR": "Greece",
    "ID": "Indonesia",
    "IN": "India",
    "IR": "Iran",
    "IS": "Iceland",
    "IT": "Italy",
    "MG": "Madagascar",
    "MM": "Myanmar",
    "MT": "Malta",
    "NO": "Norway",
    "PT": "Portugal",
    "RU": "Russia",
    "TR": "Turkey",
    "US": "United States",
}


def difficulty(km: float) -> str:
    """easy, medium or hard, from the distance of the model's best guess."""
    return "easy" if km < EASY_KM else "medium" if km < HARD_KM else "hard"


# --------------------------------------------------------------------------------------------
# The slow parts. Every model is loaded only when a cache entry is missing.
# --------------------------------------------------------------------------------------------


class Models:
    """Loads the embeddings, the flow, the explained model and DINO on first use."""

    def __init__(self, device: str, ode_steps: int):
        self.device, self.ode_steps = device, ode_steps
        self._test = self._predictor = self._locator = self._dino = None

    def embedding(self, image_id: str) -> np.ndarray:
        if self._test is None:
            from g07.data.embeddings import load_embedding_set

            print("loading the test embeddings (all shards, takes a while) ...")
            test = load_embedding_set(1_000, n_val=C.N_EVAL, n_test=None).select("test")
            self._test = (test, {str(i): k for k, i in enumerate(test.ids)})
        test, position = self._test
        return test.embeddings[position[image_id]]

    def predictor(self):
        """The flow with the notebook settings, on the CPU like in notebooks 11 and 12."""
        if self._predictor is None:
            from g07.location.model import flow_matching

            net = flow_matching.load(RUN / "model.pt")
            sampling = flow_matching.SamplingConfig(n_samples=N_SAMPLES)
            self._predictor = (flow_matching, net, sampling)
        flow_matching, net, sampling = self._predictor
        # a new predictor (and so a new random generator) per image: the result of an image
        # does not depend on which other images are computed in the same run
        return flow_matching.FlowPredictor(net, sampling=sampling, seed=SEED, device="cpu")

    def locator(self):
        if self._locator is None:
            import flow_explain

            from g07.data.encoder import load_geo_encoder
            from g07.location.model import flow_matching

            net = flow_matching.load(RUN / "model.pt").to(self.device)  # its own copy
            encoder = load_geo_encoder(self.device)
            self._locator = flow_explain.FlowLocator(encoder, net, self.ode_steps).to(self.device)
        return self._locator

    def dino(self):
        if self._dino is None:
            import flow_explain

            print("loading Grounding DINO (downloads about 700 MB the first time) ...")
            self._dino = flow_explain.load_dino(self.device)
        return self._dino


def compute(image_id: str, photo: Image.Image, models: Models, cache: Path, args) -> dict:
    """The slow results of one image: samples, best guess, Shapley values and DINO boxes.

    photo is the original. Shapley sees the 224 centre crop of it (the model input), DINO the
    centre square at full resolution (the picture the game shows)."""
    import torch

    samples_path = cache / f"{image_id}_samples.npy"
    info_path = cache / f"{image_id}.json"
    info = {} if args.force or not info_path.exists() else json.loads(info_path.read_text())

    if "guess" not in info or not samples_path.exists():
        start = time.time()
        prediction = models.predictor().predict(models.embedding(image_id)[None], [image_id])[0]
        np.save(samples_path, prediction.samples.astype(np.float32))
        info["guess"] = list(prediction.point)  # medoid of the samples
        print(f"  flow samples {time.time() - start:5.1f} s")

    if not args.skip_explain and "shapley" not in info:
        import flow_explain

        from g07.data.osv5m import image_transforms  # the 224 centre crop the model sees

        start = time.time()
        torch.manual_seed(SEED)
        target = sphere.latlon_to_xyz(np.array(info["guess"]))  # explain the best guess
        values = flow_explain.shapley_map(
            models.locator(), image_transforms(photo), target, n_perm=args.n_perm
        )
        info["shapley"] = values.tolist()
        info["shapley_settings"] = {"n_perm": args.n_perm, "grid": 8, "ode_steps": args.ode_steps}
        print(f"  shapley      {time.time() - start:5.1f} s")

    if not args.skip_explain and "square_boxes" not in info:
        import flow_explain

        processor, dino = models.dino()
        found = flow_explain.detect_boxes(to_square(photo), image_id, processor, dino)
        info["square_boxes"] = [
            {"xyxy": list(b.xyxy), "label": b.label, "score": b.score} for b in found.boxes
        ]
        info["box_size"] = [found.width, found.height]

    info_path.write_text(json.dumps(info))
    info["samples"] = np.load(samples_path).astype(np.float64)
    return info


# --------------------------------------------------------------------------------------------
# The pictures. Cheap, so they are always drawn again.
# --------------------------------------------------------------------------------------------


def to_square(photo: Image.Image) -> Image.Image:
    """The centre square of the photo: the part the model sees (its input is a 224 centre crop)."""
    left, top, side = crop_square(photo.width, photo.height)
    return photo.crop((left, top, left + side, top + side))


def save_photo(photo: Image.Image, path: Path) -> Image.Image:
    """Save the square the model sees, at its full resolution."""
    photo = to_square(photo)
    if photo.width > MAX_WIDTH:
        photo = photo.resize(
            (MAX_WIDTH, round(photo.height * MAX_WIDTH / photo.width)), Image.LANCZOS
        )
    photo.save(path, quality=90)
    return photo


def density(samples: np.ndarray):
    """(lats, lons, density) of a sample cloud on a 0.5 degree grid, like the showcase map."""
    return showcase_map.density_on_grid(Prediction(image_id="x", samples=samples), 40.0, 0.5)


def regional_density(samples: np.ndarray, extent, kappa_km: float = 40.0, n_lon: int = 720):
    """Like `density`, but on a fine grid that covers only `extent` (for the zoomed hills)."""
    lon_min, lon_max, lat_min, lat_max = extent
    step = (lon_max - lon_min) / n_lon
    lats = np.arange(lat_min + step / 2, lat_max, step)
    lons = np.arange(lon_min + step / 2, lon_max, step)
    cells = sphere.latlon_to_xyz(np.stack(np.meshgrid(lats, lons, indexing="ij"), -1)).reshape(
        -1, 3
    )
    points = sphere.latlon_to_xyz(samples)
    kappa = vmf.kappa_from_km(kappa_km)
    total = np.zeros(len(cells))
    for start in range(0, len(points), 100):  # the same vMF kernel as static_map.density_grid
        total += np.exp(kappa * (cells @ points[start : start + 100].T - 1)).sum(axis=1)
    norm = kappa / (2 * np.pi * (1 - np.exp(-2 * kappa)))
    return lats, lons, (norm * total / len(points)).reshape(len(lats), len(lons))


def zoom_extent(grid, guess, truth) -> list[float]:
    """A window around the model's hills (and the true place if it is close), aspect of EXTENT.

    The window is centred on the area where the density is within ZOOM_DECADES of its peak. It
    is ZOOM_FACTOR times as wide as that area and at least ZOOM_MIN_LON degrees. The hills rise
    to the north, so there is extra room on top.
    """
    lats, lons, values = grid
    rows, cols = np.nonzero(values >= values.max() * 10.0**-ZOOM_DECADES)
    lat_lo, lat_hi = lats[rows].min(), lats[rows].max()
    lon_lo, lon_hi = lons[cols].min(), lons[cols].max()
    near = [guess] + (
        [truth] if sphere.haversine_km(np.array(truth), np.array(guess)) < 2500 else []
    )
    for lat, lon in near:
        lat_lo, lat_hi = min(lat_lo, lat), max(lat_hi, lat)
        lon_lo, lon_hi = min(lon_lo, lon), max(lon_hi, lon)
    aspect = (EXTENT[1] - EXTENT[0]) / (EXTENT[3] - EXTENT[2])  # 2.4, the same as the world PNG
    lon_span = max(
        ZOOM_FACTOR * (lon_hi - lon_lo), ZOOM_FACTOR * (lat_hi - lat_lo) * aspect, ZOOM_MIN_LON
    )
    lon_span = min(lon_span, 360.0)
    lat_span = lon_span / aspect
    lon_min = (lon_lo + lon_hi) / 2 - lon_span / 2
    lat_min = (lat_lo + lat_hi) / 2 - lat_span * 0.4  # the body a bit low, the peaks rise north
    lon_min = float(np.clip(lon_min, -180.0, 180.0 - lon_span))  # keep the window on the map
    lat_min = float(np.clip(lat_min, -90.0, max(-90.0, 90.0 - lat_span)))
    return [round(v, 4) for v in (lon_min, lon_min + lon_span, lat_min, lat_min + lat_span)]


def draw_hills(ax, grid, extent, palette, *, peak=None, lift=10.0, lean=0.03) -> None:
    """Gradient hills in the colours of `palette`, on axes that show exactly `extent`."""
    hills.plot_gradient_hills(ax, *grid, hills.PALETTES[palette], peak=peak, lift=lift, lean=lean)
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal")  # one degree of lon is as wide as one degree of lat: linear mapping
    ax.set_axis_off()


def save_hills(grid, extent, palette, path: Path, **options) -> None:
    """The density as hills on a transparent picture of `extent`, without land (the app has it)."""
    width, height = HILLS_PX
    fig = plt.figure(figsize=(width / 100, height / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])  # the axes fill the whole picture
    draw_hills(ax, grid, extent, palette, **options)
    fig.savefig(path, transparent=True, dpi=100)
    plt.close(fig)


def zoom_options(extent) -> dict:
    """Options of the zoomed hills: own height scale (every image gets a full peak), tall lift,
    no lean (lean shifts by a share of the longitude, which is far too much in a small window)."""
    return {"peak": None, "lift": ZOOM_LIFT * (extent[3] - extent[2]), "lean": 0.0}


def crop_square(width: int, height: int) -> tuple[int, int, int]:
    """(left, top, side) of the centre square of the photo that the model sees (224 crop)."""
    side = min(width, height)
    return (width - side) // 2, (height - side) // 2, side


def heat_rgba(values: np.ndarray, width: int, height: int) -> np.ndarray:
    """The positive Shapley values (the evidence for the guess) as an RGBA picture of the photo.

    A smooth warm colour, more opaque where the value is larger. On the square photo the
    centre square is the whole picture.
    """
    left, top, side = crop_square(width, height)
    positive = np.clip(np.asarray(values, dtype=float), 0, None)
    top_value = positive.max()
    strength = positive / top_value if top_value > 0 else positive
    grid = len(strength)
    cells = np.kron(strength, np.ones((side // grid + 1, side // grid + 1)))[:side, :side]
    cells = np.clip(ndimage.gaussian_filter(cells, sigma=side / grid / 2.5), 0, 1)
    colors = matplotlib.colormaps["inferno"](0.35 + 0.65 * cells)
    colors[..., 3] = 0.85 * cells**0.8
    picture = np.zeros((height, width, 4))
    picture[top : top + side, left : left + side] = colors
    return (picture * 255).round().astype(np.uint8)


def relative_boxes(info: dict) -> list[dict]:
    """DINO boxes as {x, y, w, h, label, score}, x and w as a share of the width (0..1)."""
    width, height = info["box_size"]
    out = []
    for box in info.get("square_boxes", []):
        x0, y0, x1, y1 = box["xyxy"]
        out.append(
            {
                "x": round(x0 / width, 4),
                "y": round(y0 / height, 4),
                "w": round((x1 - x0) / width, 4),
                "h": round((y1 - y0) / height, 4),
                "label": box["label"],
                "score": round(box["score"], 3),
            }
        )
    return out


def save_preview(photo, heat, boxes, world, zoom, truth, guess, path: Path) -> None:
    """A check picture for us: photo with heatmap and boxes, the world hills and the zoomed ones.

    world and zoom are (grid, extent, palette, hill options)."""
    fig, (left, *maps) = plt.subplots(1, 3, figsize=(22, 4.5), width_ratios=[1, 2.2, 2.2])
    left.imshow(photo)
    left.imshow(heat)
    for b in boxes:
        left.add_patch(
            plt.Rectangle(
                (b["x"] * photo.width, b["y"] * photo.height),
                b["w"] * photo.width,
                b["h"] * photo.height,
                fill=False,
                color="cyan",
                lw=1.5,
            )
        )
        left.text(
            b["x"] * photo.width,
            b["y"] * photo.height,
            f"{b['label']} {b['score']:.2f}",
            color="cyan",
            fontsize=7,
            va="bottom",
        )
    left.axis("off")
    for ax, (grid, extent, palette, options) in zip(maps, (world, zoom), strict=True):
        style.world_axes(ax)  # land and coast below the hills, only in the preview
        draw_hills(ax, grid, extent, palette, **options)
        static_map.plot_markers(ax, true_latlon=truth, guess=guess)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


# --------------------------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--limit", type=int, default=0, help="only the first N images (0 = all)")
    parser.add_argument("--out", type=Path, default=DEMO / "data")
    parser.add_argument("--force", action="store_true", help="ignore the cache")
    parser.add_argument("--skip-explain", action="store_true", help="no Shapley and no DINO")
    parser.add_argument("--n-perm", type=int, default=32, help="Shapley orderings per image")
    parser.add_argument("--ode-steps", type=int, default=50, help="steps of log p in Shapley")
    parser.add_argument("--device", default=None, help="for Shapley and DINO, default: auto")
    args = parser.parse_args()

    from g07.utils import get_device

    out = args.out
    for folder in ("images", "hills", "zoom", "heat", "preview", "_cache"):
        (out / folder).mkdir(parents=True, exist_ok=True)

    pool = pd.read_csv(SELECTION, dtype={"id": str})
    if args.limit:
        pool = pool.head(args.limit)
    models = Models(str(args.device or get_device()), args.ode_steps)
    splits = pd.read_parquet(C.SHARD_SPLITS_PATH, columns=["id", "country"])
    country_of = dict(zip(splits["id"].astype(str), splits["country"].fillna(""), strict=True))

    # 1. the slow part, image by image
    results = []
    for k, row in enumerate(pool.itertuples(), start=1):
        print(f"[{k}/{len(pool)}] {row.id}")
        original = image_by_id(row.id, "test")
        photo = save_photo(original, out / "images" / f"{row.id}.jpg")
        results.append((row, photo, compute(row.id, original, models, out / "_cache", args)))

    # 2. the hills share one height scale: a sure image is a tall spike, an unsure one a low hill
    grids = [density(info["samples"]) for _, _, info in results]
    peak = max(grid[2].max() for grid in grids)

    # 3. pictures and the table
    entries = []
    for index, ((row, photo, info), grid) in enumerate(zip(results, grids, strict=True)):
        truth = (float(row.lat), float(row.lon))
        guess = tuple(info["guess"])
        km = float(sphere.haversine_km(np.array(truth), np.array(guess)))
        palette = hills.palette_for(index)  # the colours of this image, the same in both maps
        world = (grid, EXTENT, palette, {"peak": peak})  # one height scale for all images
        save_hills(*world[:3], out / "hills" / f"{row.id}.png", **world[3])
        extent = zoom_extent(grid, guess, truth)
        zoom = (regional_density(info["samples"], extent), extent, palette, zoom_options(extent))
        save_hills(*zoom[:3], out / "zoom" / f"{row.id}.png", **zoom[3])
        entry = {
            "id": row.id,
            "image": f"images/{row.id}.jpg",
            "width": photo.width,
            "height": photo.height,
            "lat": truth[0],
            "lon": truth[1],
            "country": country_of.get(row.id, ""),
            "country_name": COUNTRY_NAMES.get(
                country_of.get(row.id, ""), country_of.get(row.id, "")
            ),
            "region": row.region,
            "difficulty": difficulty(km),
            "model_guess": {"lat": guess[0], "lon": guess[1]},
            "model_km": round(km, 3),
            "model_score": int(round(float(geoscore(km)))),
            "palette": palette,
            "hills": {"path": f"hills/{row.id}.png", "extent": EXTENT},
            "zoom": {"path": f"zoom/{row.id}.png", "extent": extent},
            "heat": None,
            "boxes": [],
        }
        if "shapley" in info:
            heat = heat_rgba(np.array(info["shapley"]), photo.width, photo.height)
            Image.fromarray(heat, "RGBA").save(out / "heat" / f"{row.id}.png")
            entry["heat"] = f"heat/{row.id}.png"
            entry["boxes"] = relative_boxes(info)
            save_preview(
                photo,
                heat,
                entry["boxes"],
                world,
                zoom,
                truth,
                guess,
                out / "preview" / f"{row.id}.png",
            )
        entries.append(entry)
        print(
            f"{row.id}  {entry['difficulty']:6}  model {km:7.0f} km "
            f"(notebook 12: {row.error_km:7.0f} km)  {entry['model_score']:4d} points  "
            f"{len(entry['boxes'])} boxes"
        )

    rounds = {
        "version": 1,
        "extent": EXTENT,
        "hills_px": list(HILLS_PX),
        "palettes": hills.PALETTES,  # name -> gradient colours, the app can reuse them
        "images": entries,
    }
    (out / "rounds.json").write_text(json.dumps(rounds, indent=1))
    counts = pd.Series([e["difficulty"] for e in entries]).value_counts().to_dict()
    print(f"wrote {out / 'rounds.json'}: {len(entries)} images, {counts}")


if __name__ == "__main__":
    main()
