import numpy as np
import torch

from g07 import evaluation
from g07 import interfaces as I  # noqa: E741
from g07.location import sphere, vmf, vmf_head

OSLO, TOKYO = (59.9, 10.7), (35.7, 139.7)


def _two_clusters(n=200, seed=0):
    """Embeddings of two clusters, one per city, with the true locations."""
    rng = np.random.default_rng(seed)
    which = rng.integers(0, 2, n)
    emb = np.where(which[:, None] == 0, 3.0, -3.0) + rng.normal(0, 0.5, (n, 8))
    centres = np.array([OSLO, TOKYO])[which]
    latlon = np.clip(centres + rng.normal(0, 1.0, (n, 2)), [-90, -180], [90, 180])
    return emb.astype(np.float32), latlon.astype(np.float32)


def test_torch_nll_matches_the_numpy_density():
    rng = np.random.default_rng(1)
    log_w = torch.log_softmax(torch.tensor(rng.normal(size=(1, 3))), dim=1)
    mu_ll = np.array([[10.0, 20.0], [-40.0, 100.0], [70.0, -150.0]])
    kappa = np.array([5.0, 200.0, 3000.0])
    x_ll = np.array([[12.0, 25.0], [-39.0, 101.0]])
    mu = torch.as_tensor(sphere.latlon_to_xyz(mu_ll))
    got = vmf_head.mixture_nll(
        log_w.expand(2, -1),
        mu,
        torch.tensor(kappa).expand(2, -1),
        torch.as_tensor(sphere.latlon_to_xyz(x_ll)),
    )
    want = -vmf.vmf_mixture_logpdf(x_ll, log_w.exp().numpy()[0], mu_ll, kappa).mean()
    assert abs(got.item() - want) < 1e-6


def test_head_learns_two_clusters_and_beats_the_uniform_density():
    torch.manual_seed(0)
    emb, latlon = _two_clusters()
    head = vmf_head.fit_vmf_head(emb, latlon, k=2, epochs=60, batch_size=64)
    ids = [f"i{n}" for n in range(len(emb))]
    data = I.EmbeddingSet(ids, emb, latlon[:, 0], latlon[:, 1], [""] * len(emb), ["val"] * len(emb))
    preds = vmf_head.VmfPredictor(head, n_samples=20).predict(emb, ids)
    rows, km = evaluation.evaluate_predictions(data, preds, "vmf_mixture", "val")
    nll = next(r.value for r in rows if r.metric == "nll")
    assert nll < np.log(4 * np.pi) - 2.0
    assert np.median(km) < 500
    assert preds[0].samples.shape == (20, 2) and preds[0].mixture is not None
