"""Checks of demo/data/rounds.json, the only thing the game reads.

    .venv/bin/pytest demo/precompute

Skipped when build_data.py has not run yet. DEMO_DATA=<folder> checks another output folder.
The distance is computed here a second time, with the same plain haversine formula as the JS
of the app (R = 6371.0088), so the Python and JS results can be compared.
"""

import json
import math
import os
import shutil
import subprocess
from pathlib import Path

import pytest
from PIL import Image

from g07.location.metrics import geoscore

DATA = Path(os.environ.get("DEMO_DATA", Path(__file__).resolve().parents[1] / "data"))
ROUNDS = DATA / "rounds.json"

pytestmark = pytest.mark.skipif(not ROUNDS.exists(), reason="run build_data.py first")


def haversine_km(lat1, lon1, lat2, lon2, radius=6371.0088):
    """Great circle distance, written out as in the JS of the app."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * radius * math.asin(math.sqrt(a))


@pytest.fixture(scope="module")
def rounds():
    return json.loads(ROUNDS.read_text())


def test_ids_unique(rounds):
    ids = [e["id"] for e in rounds["images"]]
    assert ids and len(ids) == len(set(ids))


def test_files_exist_with_right_size(rounds):
    for e in rounds["images"]:
        photo = Image.open(DATA / e["image"])
        assert photo.size == (e["width"], e["height"])
        assert photo.width <= 1280
        hills = Image.open(DATA / e["hills"]["path"])
        assert hills.mode == "RGBA" and hills.size == tuple(rounds["hills_px"])
        assert e["hills"]["extent"] == [-180.0, 180.0, -58.0, 92.0]
        assert e["palette"] in rounds["palettes"]
        assert photo.width == photo.height, "the photo is the square the model sees"
        zoom = Image.open(DATA / e["zoom"]["path"])
        assert zoom.mode == "RGBA" and zoom.size == tuple(rounds["hills_px"])
        lon0, lon1, lat0, lat1 = e["zoom"]["extent"]
        assert -180 <= lon0 < lon1 <= 180 and -90 <= lat0 < lat1 <= 90
        assert (lon1 - lon0) / (lat1 - lat0) == pytest.approx(2.4, rel=1e-3)
        assert lon0 <= e["model_guess"]["lon"] <= lon1 and lat0 <= e["model_guess"]["lat"] <= lat1
        assert e["heat"] is not None, "explain step was skipped"
        heat = Image.open(DATA / e["heat"])
        assert heat.mode == "RGBA" and heat.size == photo.size


def test_scores_recomputed(rounds):
    for e in rounds["images"]:
        km = haversine_km(e["lat"], e["lon"], e["model_guess"]["lat"], e["model_guess"]["lon"])
        assert km == pytest.approx(e["model_km"], abs=0.01)
        assert e["model_score"] == round(5000 * math.exp(-km / 1492.7))
        assert e["model_score"] == round(float(geoscore(km)))


def test_difficulty_matches_distance(rounds):
    for e in rounds["images"]:
        km = e["model_km"]
        expected = "easy" if km < 100 else "medium" if km < 500 else "hard"
        assert e["difficulty"] == expected


def test_boxes_relative(rounds):
    for e in rounds["images"]:
        for b in e["boxes"]:
            assert set(b) == {"x", "y", "w", "h", "label", "score"}
            assert 0 <= b["x"] <= 1 and 0 <= b["y"] <= 1 and 0 <= b["score"] <= 1
            assert b["w"] > 0 and b["h"] > 0
            assert b["x"] + b["w"] <= 1.0001 and b["y"] + b["h"] <= 1.0001


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_js_score_matches_python(rounds):
    """Run demo/app/js/score.js under node and compare it with the Python geoscore."""
    score_js = Path(__file__).resolve().parents[1] / "app" / "js" / "score.js"
    pairs = [
        [e["lat"], e["lon"], e["model_guess"]["lat"], e["model_guess"]["lon"]]
        for e in rounds["images"]
    ]
    pairs += [[0, 0, 0, 0], [60, 10, -30, -170], [10, 179, 10, -179]]  # zero, far, date line
    script = (
        f"import {{ haversineKm, geoscore }} from {json.dumps(score_js.as_uri())};"
        f"const pairs = {json.dumps(pairs)};"
        "console.log(JSON.stringify(pairs.map(([a, b, c, d]) => {"
        "  const km = haversineKm({lat: a, lon: b}, {lat: c, lon: d});"
        "  return [km, geoscore(km)]; })));"
    )
    out = subprocess.run(
        ["node", "--input-type=module", "-e", script], capture_output=True, text=True, check=True
    )
    for (lat1, lon1, lat2, lon2), (km_js, score_js_val) in zip(
        pairs, json.loads(out.stdout), strict=True
    ):
        km_py = haversine_km(lat1, lon1, lat2, lon2)
        assert km_js == pytest.approx(km_py, abs=1e-6)
        assert score_js_val == pytest.approx(float(geoscore(km_py)), abs=1e-6)
