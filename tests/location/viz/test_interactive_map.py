# In this file LLM was used to design the tests.

import numpy as np
import pytest

from g07 import interfaces as I
from g07.location import locate
from g07.location.knn import KnnPredictor
from g07.location.viz import interactive_map


def fake_embed(image_path):
    """A fixed 8-dimensional vector, so no GeoCLIP model is needed."""
    return np.ones(8, dtype=np.float32)


def fake_predictor(k=5):
    """A kNN over 30 fake training images, all in Oslo."""
    rng = np.random.default_rng(0)
    emb = I.EmbeddingSet(
        ids=[f"i{n}" for n in range(30)],
        embeddings=rng.normal(size=(30, 8)),
        lat=np.full(30, 59.9),
        lon=np.full(30, 10.7),
        country=["NO"] * 30,
        split=["train"] * 30,
    )
    return KnnPredictor(emb.select("train"), k=k)


def test_best_guess_prefers_point_then_samples():
    assert interactive_map.best_guess(I.Prediction("x", point=(10.0, 20.0))) == (10.0, 20.0)
    lat, lon = interactive_map.best_guess(I.Prediction("x", samples=[[10.0, 20.0], [10.0, 22.0]]))
    assert abs(lat - 10.0) < 0.1 and abs(lon - 21.0) < 0.1


def test_countries_alone_cannot_be_mapped():
    with pytest.raises(ValueError):
        interactive_map.best_guess(I.Prediction("x", country_probs={"NO": 1.0}))


def test_save_interactive_map_writes_html_with_all_layers(tmp_path):
    out = interactive_map.save_interactive_map(
        interactive_map.demo_prediction(),
        tmp_path / "sub" / "m.html",
        truth=(59.4, 10.4),
        title="t",
    )
    html = out.read_text()
    assert "leaflet" in html.lower()
    assert "true location" in html


def test_map_with_only_a_point_still_works(tmp_path):
    out = interactive_map.save_interactive_map(
        I.Prediction("x", point=(48.9, 2.3)), tmp_path / "m.html"
    )
    assert out.exists()


def test_locate_runs_end_to_end(tmp_path):
    image = tmp_path / "photo.jpg"
    image.write_bytes(b"x")  # the fake embedder does not read it, the file only has to exist
    pred = locate.locate(
        image, fake_embed, fake_predictor(), tmp_path / "out" / "map.html", truth=(59.4, 10.4)
    )
    assert pred.image_id == "photo.jpg"
    assert pred.country_probs == {"NO": 1.0}
    assert abs(pred.point[0] - 59.9) < 0.1
    assert "true location" in (tmp_path / "out" / "map.html").read_text()


def test_locate_rejects_a_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        locate.locate(tmp_path / "nope.jpg", fake_embed, fake_predictor(), tmp_path / "map.html")
