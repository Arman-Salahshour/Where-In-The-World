"""Explain our final flow matching model with Arman's attribution and cue code.

Arman's package `g07.explain` cannot be imported as a whole right now: its `__init__` imports
`explain/flow.py`, which needs an older flow module that no longer exists. The single files we
need (`attribution.py`, `faithfulness.py`, `cues.py`) are fine. So we register an empty stand-in
for the package first. Python then loads only the files we ask for and skips the broken
`__init__`. Nothing in `src/` is changed.

FlowLocator is the explained model: GeoCLIP encoder + our FlowNet. It has the interface that
`attribution.shapley` expects: `parameters()` and `score(images, target)`, where the score is
the log density of the flow at the target place (as in Arman's flow experiments).
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import torch
from torch import nn

import g07


def _stub_explain_package() -> None:
    """Put an empty `g07.explain` package in sys.modules, so its __init__ is never run."""
    if "g07.explain" in sys.modules:
        return
    stub = types.ModuleType("g07.explain")
    stub.__path__ = [str(Path(g07.__file__).parent / "explain")]  # where the submodules live
    sys.modules["g07.explain"] = stub


_stub_explain_package()

from g07.explain import attribution, cues  # noqa: E402  (must come after the stub)
from g07.location.model import flow_matching  # noqa: E402


class FlowLocator(nn.Module):
    """Pixels in [0, 1] (B, 3, 224, 224) -> log p(target place | image) of the flow."""

    def __init__(self, encoder: nn.Module, net: flow_matching.FlowNet, ode_steps: int = 50):
        super().__init__()
        self.encoder = encoder.eval().requires_grad_(False)
        self.net = net.eval().requires_grad_(False)
        self.ode_steps = ode_steps

    def score(self, images: torch.Tensor, target) -> torch.Tensor:
        """Log density at the target, a unit vector (3,) for all images or (B, 3)."""
        target = torch.as_tensor(target, dtype=torch.float32, device=images.device)
        embeddings = self.encoder(images).float()
        points = target.expand(len(images), 3) if target.dim() == 1 else target
        return flow_matching.log_density(
            self.net, embeddings, points.contiguous(), steps=self.ode_steps
        )


def shapley_map(model: FlowLocator, image: torch.Tensor, target_xyz, n_perm: int, grid: int = 8):
    """Shapley value of each of grid x grid regions of one (3, 224, 224) image, shape (grid, grid).

    A region that is "absent" is blurred. Positive values speak for the target place.
    """
    target = torch.as_tensor(target_xyz, dtype=torch.float32)[None]  # one target for one image
    values, _ = attribution.shapley(model, image[None], targets=target, n_perm=n_perm, grid=grid)
    return values[0]


def load_dino(device):
    """Grounding DINO (downloads the weights from HuggingFace on first use)."""
    return cues.load_dino(device=device)


def detect_boxes(image, image_id, processor, model):
    """DINO cue boxes of an original PIL image, as J1 ImageBoxes in pixels."""
    return cues.detect_cues(image, image_id, processor, model)
