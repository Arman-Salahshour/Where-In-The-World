"""Precompute one infused Demo Mode image with the existing demo pipeline.

Uses build_data.Models, build_data.compute, and the same image encoder,
flow sampling, Shapley attribution, DINO detection, and rendering functions
as build_data.py. The only different input is the infused JPEG embedding.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

import build_data


IMAGE_ID = "metadata_infused_image"
SOURCE_ID = "771599460194705"
DATA = Path(__file__).resolve().parents[1] / "data"
DEFAULT_RUN = Path(
    "/fp/projects01/ec674/jannikr/large/output/location/flow_matching"
)


class DemoModels(build_data.Models):
    """Use the normal demo models with the infused image's fresh embedding."""

    def __init__(self, device: str, ode_steps: int, embedding: np.ndarray):
        """
        Input:
            device: Model device for Shapley and DINO.
            ode_steps: Original demo explanation integration steps.
            embedding: Recomputed embedding for the infused JPEG.
        Output:
            None: Initializes the existing model-loading implementation.
        """
        super().__init__(device, ode_steps)
        self.demo_embedding = embedding

    def embedding(self, image_id: str) -> np.ndarray:
        """
        Input:
            image_id: ID requested by the original compute pipeline.
        Output:
            embedding: Fresh image embedding, not the original dataset vector.
        """
        if image_id != IMAGE_ID:
            raise ValueError(f"Unexpected demo image ID: {image_id}")
        return self.demo_embedding


def main() -> None:
    """
    Input:
        None: Reads CLI options, the infused JPEG, and existing ground truth.
    Output:
        None: Saves the normal demo assets for the infused image.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default=None)
    parser.add_argument("--n-perm", type=int, default=32)
    parser.add_argument("--ode-steps", type=int, default=50)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_RUN / "model.pt")
    args = parser.parse_args()

    from g07.data.encoder import embed_image
    from g07.data.encoder import load_geo_encoder
    from g07.utils import get_device

    checkpoint = args.checkpoint.expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Trained flow checkpoint not found: {checkpoint}")
    if checkpoint.name != "model.pt":
        raise ValueError("build_data.Models expects the checkpoint named model.pt")
    build_data.RUN = checkpoint.parent

    photo_path = DATA / "images" / f"{IMAGE_ID}.jpg"
    if not photo_path.is_file():
        raise FileNotFoundError(f"Infused image not found: {photo_path}")
    source_hash = hashlib.sha256(photo_path.read_bytes()).hexdigest()

    rounds = json.loads((DATA / "rounds.json").read_text())
    original = next(
        item for item in rounds["images"] if item["id"] == SOURCE_ID
    )
    with Image.open(photo_path) as image:
        photo = image.convert("RGB")
    if photo.width != photo.height:
        raise ValueError("The infused JPEG must be the square image shown in the game")

    device = str(args.device or get_device())
    print(f"Embedding {photo_path} with the existing GeoCLIP encoder", flush=True)
    encoder = load_geo_encoder(device)
    embedding = embed_image(encoder, photo_path)
    del encoder

    cache = DATA / "_cache"
    cache.mkdir(parents=True, exist_ok=True)
    np.save(cache / f"{IMAGE_ID}_embedding.npy", embedding)

    models = DemoModels(device, args.ode_steps, embedding)
    # Use the original computation function, which already converts Shapley
    # results with .tolist() and uses the normal DINO/cropping behavior.
    # Separate caches by image content so modified pixels never reuse old results.
    image_cache = cache / f"{IMAGE_ID}_{source_hash[:16]}"
    image_cache.mkdir(parents=True, exist_ok=True)
    options = SimpleNamespace(
        force=args.force,
        skip_explain=False,
        n_perm=args.n_perm,
        ode_steps=args.ode_steps,
    )
    print("Computing flow samples, Shapley attribution, and DINO boxes", flush=True)
    info = build_data.compute(IMAGE_ID, photo, models, image_cache, options)

    samples = info["samples"]
    truth = np.array([original["lat"], original["lon"]])
    guess = np.array(info["guess"])
    distance = float(build_data.sphere.haversine_km(truth, guess))
    grid = build_data.density(samples)
    # Retain the original image's palette and reuse the existing rendering helpers.
    palette = original["palette"]
    peak = float(grid[2].max())

    paths = {
        "hills": DATA / "hills" / f"{IMAGE_ID}.png",
        "zoom": DATA / "zoom" / f"{IMAGE_ID}.png",
        "heat": DATA / "heat" / f"{IMAGE_ID}.png",
    }
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)

    build_data.save_hills(grid, build_data.EXTENT, palette, paths["hills"], peak=peak)
    extent = build_data.zoom_extent(grid, guess, truth)
    zoom_grid = build_data.regional_density(samples, extent)
    build_data.save_hills(
        zoom_grid, extent, palette, paths["zoom"],
        **build_data.zoom_options(extent),
    )
    heat = build_data.heat_rgba(
        np.asarray(info["shapley"]), photo.width, photo.height
    )
    Image.fromarray(heat, "RGBA").save(paths["heat"])

    if hashlib.sha256(photo_path.read_bytes()).hexdigest() != source_hash:
        raise RuntimeError("Infused image changed during computation")

    entry = {
        **original,
        "id": IMAGE_ID,
        "image": f"images/{IMAGE_ID}.jpg",
        "width": photo.width,
        "height": photo.height,
        "model_guess": {"lat": float(guess[0]), "lon": float(guess[1])},
        "model_km": round(distance, 3),
        "model_score": int(round(float(build_data.geoscore(distance)))),
        "difficulty": build_data.difficulty(distance),
        "hills": {"path": f"hills/{IMAGE_ID}.png", "extent": build_data.EXTENT},
        "zoom": {"path": f"zoom/{IMAGE_ID}.png", "extent": extent},
        "heat": f"heat/{IMAGE_ID}.png",
        "boxes": build_data.relative_boxes(info),
        "source_sha256": source_hash,
    }
    (DATA / "demo_round.json").write_text(json.dumps(entry, indent=2))
    print(
        f"Saved demo_round.json: model {distance:.1f} km, "
        f"{entry['model_score']} points",
        flush=True,
    )


if __name__ == "__main__":
    main()
