import numpy as np
import pytest

import g07.contract_demo as contract_demo
import g07.interfaces as I

# In this file LLM was used to design the tests.


def test_examples_are_valid_and_round_trip(tmp_path):
    ex = I.examples()

    ex["embeddings"].save(tmp_path / "e.npz")
    back = I.EmbeddingSet.load(tmp_path / "e.npz")
    assert back.ids == ex["embeddings"].ids
    assert back.country == ex["embeddings"].country
    assert np.allclose(back.embeddings, ex["embeddings"].embeddings)

    I.save_predictions(ex["predictions"], tmp_path / "p.json")
    preds = I.load_predictions(tmp_path / "p.json")
    assert preds[0].country_probs == ex["predictions"][0].country_probs
    assert np.allclose(preds[0].samples, ex["predictions"][0].samples)
    assert preds[1].samples is None

    I.save_boxes(ex["boxes"], tmp_path / "b.json")
    boxes = I.load_boxes(tmp_path / "b.json")
    assert boxes[0].boxes[0].xyxy == (40.0, 60.0, 180.0, 110.0)
    assert boxes[1].boxes == []

    I.write_results(ex["rows"], tmp_path / "r.json", run_info={"seed": 0})
    run, rows = I.read_results(tmp_path / "r.json")
    assert run == {"seed": 0}
    assert rows == ex["rows"]


def test_embedding_select_split():
    train = I.examples()["embeddings"].select("train")
    assert train.ids == ["img0", "img1"]
    assert train.embeddings.shape == (2, 8)


def test_embedding_set_rejects_bad_input():
    with pytest.raises(ValueError):
        I.EmbeddingSet(["a"], np.zeros((2, 3)), [0.0], [0.0], ["NO"], ["train"])
    with pytest.raises(ValueError):
        I.EmbeddingSet(["a"], np.zeros((1, 3)), [0.0], [0.0], ["NO"], ["training"])


def test_prediction_needs_content():
    with pytest.raises(ValueError):
        I.Prediction("x")


def test_prediction_probabilities_must_sum_to_one():
    with pytest.raises(ValueError):
        I.Prediction("x", country_probs={"NO": 0.5, "SE": 0.2})
    with pytest.raises(ValueError):
        I.Prediction("x", country_probs={"NO": 1.5, "SE": -0.5})


def test_prediction_coordinate_checks():
    with pytest.raises(ValueError):
        I.Prediction("x", point=(10.7, 190.0))  # lon out of range
    with pytest.raises(ValueError):
        I.Prediction("x", point=(151.2, -33.9))  # Sydney as (lon, lat) is caught, lat > 90
    with pytest.raises(ValueError):
        I.Prediction("x", point=(95.0, 0.0))
    with pytest.raises(ValueError):
        I.Prediction("x", samples=np.zeros((5, 3)))
    I.Prediction("x", point=(90.0, 180.0))  # the edges are fine


def test_box_validation():
    with pytest.raises(ValueError):
        I.Box((0, 0, 10, 10), "banana", 0.5)
    with pytest.raises(ValueError):
        I.Box((0, 0, 10, 10), "text", 1.5)
    with pytest.raises(ValueError):
        I.ImageBoxes("x", 100, 100, [I.Box((50, 50, 150, 80), "text", 0.5)])  # outside the image
    with pytest.raises(ValueError):
        I.ImageBoxes("x", 100, 100, [I.Box((50, 50, 50, 80), "text", 0.5)])  # empty


def test_clip_box_makes_detector_output_valid():
    clipped = I.clip_box((-5, 10, 120, 90), 100, 100)
    assert clipped == (0.0, 10.0, 100.0, 90.0)
    I.ImageBoxes("x", 100, 100, [I.Box(clipped, "sign", 0.9)])


def test_results_reject_non_finite():
    with pytest.raises(ValueError):
        I.ResultRow("m", "test", "nll", float("nan"), n=3)


def test_demo_writes_all_files(tmp_path):
    contract_demo.main(str(tmp_path))
    for name in ("embeddings.npz", "predictions.json", "boxes.json", "results.json"):
        assert (tmp_path / name).exists()


def test_mixture_survives_json_and_invalid_weights_are_rejected():
    pred = I.Prediction("x", mixture=I.VmfMixture([0.3, 0.7], [[0, 0], [10, 10]], [50.0, 80.0]))
    back = I.Prediction.from_dict(pred.to_dict())
    assert np.allclose(back.mixture.weights, [0.3, 0.7])
    assert np.allclose(back.mixture.mus, [[0, 0], [10, 10]])
    with pytest.raises(ValueError):
        I.VmfMixture([0.5, 0.2], [[0, 0], [10, 10]], [50.0, 80.0])
