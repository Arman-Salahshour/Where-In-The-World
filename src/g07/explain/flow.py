"""The flow model (A) as the explained model: pixels -> log p(location | image).

The country head explains the logit of a class. The flow has no classes, so the target is a
location x (unit vector) and the score is the log density of the flow at x. The density comes
from the same ODE as `flow_matching.log_density_batch`, rewritten in torch so that gradients
reach the embedding (and through the encoder the pixels).
Step-by-step version: notebooks/04_explain.ipynb, section 6.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

import g07.constants as C
from g07.interfaces import read_results
from g07.location import sphere
from g07.location.flow_matching import FlowPredictor, VelocityNet

# A14: the flow trained on all train images
FLOW_DIR = Path("/fp/projects01/ec674/g07_shared/flow_matching_full")
# a prediction within this distance counts as correct (the "country" scale of OSV-5M)
CORRECT_KM = 750.0
# ODE steps of log p in attribution: max error 0.11 nats vs 100 steps on the full model,
# 5% of the spread of log p between images (20 steps: 0.36, notebook 04 section 6.3)
ODE_STEPS = 50


def exp_map_xyz(x, v):
    """Walk from the unit vectors x (N, 3) along the tangent vectors v (N, 3)."""
    theta = v.norm(dim=-1, keepdim=True)
    # sinc(z) = sin(pi z) / (pi z), so sinc(theta / pi) = sin(theta) / theta, finite at 0
    y = torch.cos(theta) * x + torch.sinc(theta / math.pi) * v
    # back onto the sphere: the ODE steps from x with the velocity of the halfway point, which
    # is not exactly tangent at x (sphere.exp_map does the same through lat/lon)
    return nn.functional.normalize(y, dim=-1)


def tangent_basis_xyz(x):
    """Two unit vectors orthogonal to each x (N, 3) and to each other.
    new_tensor keeps the device and dtype of x (GPU, float64 checks)."""
    z_axis = x.new_tensor([0.0, 0.0, 1.0]).expand_as(x)
    x_axis = x.new_tensor([1.0, 0.0, 0.0]).expand_as(x)
    helper = torch.where(x[:, 2:3].abs() < 0.9, z_axis, x_axis)
    first = nn.functional.normalize(torch.cross(x, helper, dim=-1), dim=-1)
    return first, torch.cross(x, first, dim=-1)


def divergence(net, x, t, cond):
    """Divergence of the velocity on the sphere at x (N,): sum of e . (J e) over the two
    tangent directions e. The basis is not detached: it moves with x, so with the embedding."""
    total = 0.0
    for e in tangent_basis_xyz(x):
        _, change = torch.func.jvp(lambda p: net(p, t, cond), (x,), (e,))
        total = total + (change * e).sum(-1)
    return total


def log_density(net, cond, xyz, steps=20):
    """
    Input:
        net: VelocityNet
        cond: embeddings (N, 512); gradients flow back to them
        xyz: locations as unit vectors (N, 3), or one location (3,) for all rows
        steps: midpoint steps of the ODE (100 in the NLL metric)
    Output:
        (N,) log density per steradian, the same as flow_matching.flow_log_density
    """
    x = xyz.expand(len(cond), 3) if xyz.dim() == 1 else xyz
    h = 1.0 / steps
    integral = 0.0
    for i in range(steps):
        t = 1.0 - i * h
        now = torch.full((len(x), 1), t, device=x.device, dtype=x.dtype)
        mid = torch.full((len(x), 1), t - 0.5 * h, device=x.device, dtype=x.dtype)
        # walk back from t = 1 to the noise, the divergence is taken halfway through each step
        halfway = exp_map_xyz(x, -0.5 * h * net(x, now, cond))
        integral = integral + h * divergence(net, halfway, mid, cond)
        x = exp_map_xyz(x, -h * net(halfway, mid, cond))
    return -math.log(4 * math.pi) - integral


def to_xyz(latlon, device=None):
    """(N, 2) or (2,) lat/lon in degrees -> float32 unit vectors on `device`."""
    return torch.as_tensor(sphere.latlon_to_xyz(latlon), dtype=torch.float32, device=device)


def load_flow(flow_dir=FLOW_DIR):
    """Frozen VelocityNet of a training run (flow_matching.pt + results.json) and its settings."""
    flow_dir = Path(flow_dir)
    run_info, _ = read_results(flow_dir / "results.json")
    net = VelocityNet(cond_dim=512, hidden=tuple(run_info.get("hidden", (512, 512, 256))))
    net.load_state_dict(torch.load(flow_dir / "flow_matching.pt", map_location="cpu"))
    return net.eval().requires_grad_(False), run_info


class GeoLocator(nn.Module):
    """Frozen encoder + flow: pixels in [0, 1] (B, 3, 224, 224) -> log p(target location).

    Same interface as GeoClassifier, so every attribution and evaluation function takes it:
        score(x, targets)       what attribution explains: log p (the classifier: the logit)
        measure(x, target)      what the curves measure: log p (the classifier: the probability)
        relative(v, full)       a curve relative to the full image: v - full (classifier: v / full)
    targets are unit vectors (B, 3), or one (3,) for all images.
    """

    def __init__(self, flow, encoder, ode_steps=ODE_STEPS):
        super().__init__()
        self.flow = flow
        self.encoder = encoder
        self.ode_steps = ode_steps

    def forward(self, x):
        return self.encoder(x)

    def score(self, x, targets):
        targets = torch.as_tensor(targets, device=x.device, dtype=torch.float32)
        return log_density(self.flow, self.encoder(x), targets, steps=self.ode_steps)

    def measure(self, x, target):
        return self.score(x, target)

    @staticmethod
    def relative(values, full):
        return values - full

    def predict(self, x):
        raise ValueError("the flow has no argmax: pass the target locations (flow_predictions)")


def load_locator(flow_dir=FLOW_DIR, device=None, ode_steps=ODE_STEPS):
    """Frozen GeoCLIP encoder + flow as one GeoLocator, in eval mode."""
    from g07.data.encoder import load_geo_encoder  # heavy import, only when the model is needed
    from g07.utils import get_device

    device = device or get_device()
    flow, _ = load_flow(flow_dir)
    return GeoLocator(flow, load_geo_encoder(device), ode_steps).to(device).eval()


def second_location(samples, point, min_km=2000.0):
    """Target of the sanity check: the medoid of the samples at least min_km from the
    prediction (a second mode); without such samples the farthest sample."""
    far = sphere.haversine_km(samples, np.asarray(point)) >= min_km
    if not far.any():
        return samples[sphere.haversine_km(samples, np.asarray(point)).argmax()]
    rest = samples[far]
    distances = sphere.haversine_km(rest[:, None, :], rest[None, :, :])
    return rest[distances.sum(axis=1).argmin()]


def flow_predictions(flow, emb_set, n_samples=50, seed=C.SEED, correct_km=CORRECT_KM):
    """
    Input:
        flow: VelocityNet
        emb_set: EmbeddingSet restricted to the test split
    Output:
        DataFrame with id, country, lat, lon, pred_lat, pred_lon (medoid of the samples),
        alt_lat, alt_lon (second_location), alt_km (its distance to the prediction; below
        2000 km when the flow has no distant mode), error_km and correct (error_km < correct_km)
    """
    # FlowPredictor moves the net to the CPU, so it gets a copy
    predictor = FlowPredictor(copy.deepcopy(flow), n_samples=n_samples, seed=seed)
    predictions = predictor.predict(emb_set.embeddings, emb_set.ids)

    point = np.array([p.point for p in predictions])
    alt = np.array([second_location(p.samples, p.point) for p in predictions])
    truth = np.column_stack((emb_set.lat, emb_set.lon))
    error = sphere.haversine_km(truth, point)
    return pd.DataFrame(
        {
            "id": emb_set.ids,
            "country": emb_set.country,
            "lat": truth[:, 0],
            "lon": truth[:, 1],
            "pred_lat": point[:, 0],
            "pred_lon": point[:, 1],
            "alt_lat": alt[:, 0],
            "alt_lon": alt[:, 1],
            "alt_km": sphere.haversine_km(point, alt),
            "error_km": error,
            "correct": error < correct_km,
        }
    )


# A3-A7 on the flow: outputs next to the country ones, in output/explain_flow/
FLOW_EXPLAIN_DIR = C.OUTPUT_DIR / "explain_flow"
FLOW_IDS_PATH = FLOW_EXPLAIN_DIR / "explain_ids.csv"


def explain_dir(kind):
    """Output folder of the explainability runs: country head or flow."""
    return FLOW_EXPLAIN_DIR if kind == "flow" else C.OUTPUT_DIR / "explain"


def load_explained_model(kind, head_path=None, flow_dir=FLOW_DIR, ode_steps=ODE_STEPS, device=None):
    """The model the scripts explain: GeoClassifier ("country") or GeoLocator ("flow")."""
    if kind == "flow":
        return load_locator(flow_dir, device, ode_steps)
    from g07.explain.model import HEAD_PATH, load_classifier

    return load_classifier(head_path or HEAD_PATH, device)
