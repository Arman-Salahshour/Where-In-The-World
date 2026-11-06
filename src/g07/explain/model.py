"""The model we explain: frozen GeoCLIP encoder + country head, pixels -> logits."""

from __future__ import annotations

import torch
from torch import nn

import g07.constants as C
from g07.models.baselines import MLP
from g07.utils import get_device

HEAD_PATH = C.OUTPUT_DIR / "baselines" / "country_mlp.pt"


class GeoClassifier(nn.Module):
    """Frozen encoder + country head: pixels in [0, 1] (B, 3, 224, 224) -> logits (B, C)."""

    def __init__(self, header, encoder, countries):
        super().__init__()
        self.header = header
        self.encoder = encoder
        self.countries = countries

    def forward(self, x):
        emb = self.encoder(x)
        logits = self.header(emb)
        return logits

    # the interface the attribution and evaluation functions use (GeoLocator has the same)
    def score(self, x, targets):
        """What attribution explains: the logit of the target class, one class per image or
        one class for all."""
        logits = self(x)
        targets = torch.as_tensor(targets, device=logits.device)
        if targets.dim() == 0:
            return logits[:, targets]
        return logits[torch.arange(len(logits), device=logits.device), targets]

    def measure(self, x, target):
        """What the deletion/insertion curves measure: the probability of the target class."""
        return nn.functional.softmax(self(x), dim=1)[:, int(target)]

    @staticmethod
    def relative(values, full):
        """A curve relative to the full image: 1 = the full-image level."""
        return values / full

    def predict(self, x):
        """Default target: the predicted class."""
        return self(x).argmax(dim=1)


def get_country_predictor_head(path=HEAD_PATH):
    """
    Input:
        path: checkpoint written by scripts/location/run_baselines.py
    Output:
        head: frozen MLP, embeddings (B, 512) -> logits (B, C)
        countries: country code of each logit index
    """
    ckpt = torch.load(path, map_location="cpu")
    head = MLP(ckpt["input_dim"], len(ckpt["countries"]))
    head.load_state_dict(ckpt["state_dict"])
    head.eval().requires_grad_(False)
    return head, ckpt["countries"]


def load_classifier(head_path=HEAD_PATH, device=None):
    """Frozen GeoCLIP encoder + country head as one GeoClassifier, in eval mode."""
    from g07.data.encoder import load_geo_encoder  # heavy import, only when the model is needed

    device = device or get_device()
    head, countries = get_country_predictor_head(head_path)
    return GeoClassifier(head, load_geo_encoder(device), countries).to(device).eval()


def top_classes(model, images, k=2, chunk=32):
    """The k highest-scoring classes per image, (N, k) on the CPU. Column 0 is the prediction."""
    device = next(model.parameters()).device
    out = []
    with torch.inference_mode():
        for batch in images.split(chunk):
            out.append(model(batch.to(device)).topk(k, dim=1).indices.cpu())
    return torch.cat(out)
