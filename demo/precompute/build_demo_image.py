"""Recompute Demo Mode's third round from the exact modified JPEG shown to players.

Run from repository root after installing project dependencies and obtaining the
trained flow checkpoint at the configured cluster location:

    python demo/precompute/build_demo_image.py

This writes demo/data/demo_round.json and new model-only files under demo/data/.
It never changes rounds.json or the original round's precomputed model outputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

import build_data


build_data.RUN = Path(
    "/fp/projects01/ec674/jannikr/large/output/location/flow_matching"
)

IMAGE_ID = "metadata_infused_image"
SOURCE_ID = "771599460194705"
DATA = Path(__file__).resolve().parents[1] / "data"


def calculate_prediction(photo_path: Path, models, n_perm: int, ode_steps: int):
    """
    Input:
        photo_path: Exact modified image file displayed in the browser.
        models: Lazy-loaded precompute models.
        n_perm: Number of Shapley permutations.
        ode_steps: Number of explanation integration steps.
    Output:
        prediction_data: Samples, model guess, explanations, and object boxes.
    """
    import torch

    from g07.data.encoder import embed_image
    from g07.data.encoder import load_geo_encoder
    from g07.data.osv5m import image_transforms
    from g07.location import sphere

    import flow_explain

    device = models.device
    encoder = load_geo_encoder(device)
    embedding = embed_image(encoder, photo_path)
    prediction = models.predictor().predict(embedding[None], [IMAGE_ID])[0]
    guess = [float(value) for value in prediction.point]

    with Image.open(photo_path) as source:
        photo = source.convert("RGB")

    torch.manual_seed(build_data.SEED)
    target = sphere.latlon_to_xyz(np.array(guess))
    attribution = flow_explain.shapley_map(
        models.locator(), image_transforms(photo), target, n_perm=n_perm
    )

    processor, dino = models.dino()
    found = flow_explain.detect_boxes(photo, IMAGE_ID, processor, dino)
    boxes = [
        {"xyxy": list(box.xyxy), "label": box.label, "score": box.score}
        for box in found.boxes
    ]
    return {
        "embedding": embedding,
        "samples": prediction.samples.astype(np.float64),
        "guess": guess,
        "shapley": attribution.detach().cpu().numpy(),
        "square_boxes": boxes,
        "box_size": [found.width, found.height],
        "photo": photo,
    }


def main():
    """
    Input:
        None: Reads the modified photo and regular-round ground truth.
    Output:
        None: Writes recomputed assets and metadata for Demo Mode.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default=None, help="Model device (default: auto)")
    parser.add_argument("--n-perm", type=int, default=32)
    parser.add_argument("--ode-steps", type=int, default=50)
    args = parser.parse_args()

    from g07.utils import get_device

    photo_path = DATA / "images" / f"{IMAGE_ID}.jpg"
    if not photo_path.is_file():
        raise FileNotFoundError(f"Infused photo not found: {photo_path}")
    if not (build_data.RUN / "model.pt").is_file():
        raise FileNotFoundError(
            "Trained checkpoint missing: "
            f"{build_data.RUN / 'model.pt'}. "
            "You must run this script with the trained flow model available."
        )

    rounds = json.loads((DATA / "rounds.json").read_text())
    original = next(entry for entry in rounds["images"] if entry["id"] == SOURCE_ID)
    models = build_data.Models(str(args.device or get_device()), args.ode_steps)
    values = calculate_prediction(photo_path, models, args.n_perm, args.ode_steps)

    truth = np.array([original["lat"], original["lon"]])
    guess = np.array(values["guess"])
    samples = values["samples"]
    distance = float(build_data.sphere.haversine_km(truth, guess))
    grid = build_data.density(samples)
    # Keep this new third-round model view self-consistent: its peaks come from
    # the modified image's sampled distribution, not the original JPEG.
    peak = float(grid[2].max())
    palette = original["palette"]
    paths = {
        "hills": DATA / "hills" / f"{IMAGE_ID}.png",
        "zoom": DATA / "zoom" / f"{IMAGE_ID}.png",
        "heat": DATA / "heat" / f"{IMAGE_ID}.png",
        "embedding": DATA / "_cache" / f"{IMAGE_ID}_embedding.npy",
    }
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)

    build_data.save_hills(
        grid, build_data.EXTENT, palette, paths["hills"], peak=peak
    )
    extent = build_data.zoom_extent(grid, guess, truth)
    regional_grid = build_data.regional_density(samples, extent)
    build_data.save_hills(
        regional_grid,
        extent,
        palette,
        paths["zoom"],
        **build_data.zoom_options(extent),
    )
    heat = build_data.heat_rgba(
        values["shapley"], values["photo"].width, values["photo"].height
    )
    Image.fromarray(heat, "RGBA").save(paths["heat"])
    np.save(paths["embedding"], values["embedding"])

    entry = {
        **original,
        "id": IMAGE_ID,
        "image": f"images/{IMAGE_ID}.jpg",
        "width": values["photo"].width,
        "height": values["photo"].height,
        "model_guess": {"lat": float(guess[0]), "lon": float(guess[1])},
        "model_km": round(distance, 3),
        "model_score": int(round(float(build_data.geoscore(distance)))),
        "difficulty": build_data.difficulty(distance),
        "hills": {"path": f"hills/{IMAGE_ID}.png", "extent": build_data.EXTENT},
        "zoom": {"path": f"zoom/{IMAGE_ID}.png", "extent": extent},
        "heat": f"heat/{IMAGE_ID}.png",
        "boxes": build_data.relative_boxes(values),
        "source_sha256": hashlib.sha256(photo_path.read_bytes()).hexdigest(),
    }
    (DATA / "demo_round.json").write_text(json.dumps(entry, indent=2))
    print(f"Wrote demo_round.json: model {distance:.1f} km, {entry['model_score']} points")


if __name__ == "__main__":
    main()
