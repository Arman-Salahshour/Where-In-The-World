import numpy as np
import pytest

from g07 import interfaces as I
from g07.location import locate, worldmap

# In this file LLM was used to design the tests.


def test_best_guess_prefers_point_then_samples():
    assert worldmap.best_guess(I.Prediction("x", point=(10.0, 20.0))) == (10.0, 20.0)
    lat, lon = worldmap.best_guess(I.Prediction("x", samples=[[10.0, 20.0], [10.0, 22.0]]))
    assert abs(lat - 10.0) < 0.1 and abs(lon - 21.0) < 0.1


def test_countries_alone_cannot_be_mapped():
    with pytest.raises(ValueError):
        worldmap.best_guess(I.Prediction("x", country_probs={"NO": 1.0}))


def test_save_map_writes_html_with_all_layers(tmp_path):
    out = worldmap.save_map(
        worldmap.demo_prediction(), tmp_path / "sub" / "m.html", truth=(59.4, 10.4), title="t"
    )
    html = out.read_text()
    assert "leaflet" in html.lower()
    assert "true location" in html


def test_map_with_only_a_point_still_works(tmp_path):
    out = worldmap.save_map(I.Prediction("x", point=(48.9, 2.3)), tmp_path / "m.html")
    assert out.exists()


def test_locate_runs_end_to_end(tmp_path):
    image = tmp_path / "photo.jpg"
    image.write_bytes(b"not really a jpeg, the placeholder embedder only hashes the bytes")
    pred = locate.locate(image, tmp_path / "out" / "map.html")
    assert (tmp_path / "out" / "map.html").exists()
    assert pred.image_id == "photo.jpg"
    # the placeholder is deterministic: the same file gives the same embedding
    embed = locate.HashEmbedder()
    assert np.array_equal(embed(image), embed(image))


def test_locate_rejects_a_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        locate.locate(tmp_path / "nope.jpg", tmp_path / "map.html")


def test_knn_from_stored_embeddings_gives_a_map(tmp_path):
    rng = np.random.default_rng(0)
    emb = I.EmbeddingSet(
        ids=[f"i{n}" for n in range(30)],
        embeddings=rng.normal(size=(30, 8)),
        lat=np.full(30, 59.9),
        lon=np.full(30, 10.7),
        country=["NO"] * 30,
        split=["train"] * 30,
    )
    emb.save(tmp_path / "e.npz")
    image = tmp_path / "photo.jpg"
    image.write_bytes(b"x")
    predictor = locate.knn_from_stored(tmp_path / "e.npz", k=5)
    pred = locate.locate(image, tmp_path / "map.html", predictor=predictor)
    assert pred.country_probs == {"NO": 1.0}
    assert abs(pred.point[0] - 59.9) < 0.1


def test_main_dummy_writes_the_map(tmp_path):
    image = tmp_path / "photo.jpg"
    image.write_bytes(b"x")
    locate.main([str(image), str(tmp_path / "m.html"), "--dummy", "--truth", "59.4,10.4"])
    assert "true location" in (tmp_path / "m.html").read_text()
