"""Small CPU MLP predictors implementing the shared J1 Predictor contract."""

from collections.abc import Sequence

import numpy as np
import torch
from torch import nn

from g07.interfaces import Prediction


class MLP(nn.Module):
    """Shared two-hidden-layer baseline architecture."""

    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, output_dim),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.network(inputs)


class CountryPredictor:
    """J1-compatible country probability predictor."""

    name = "country_mlp"

    def __init__(self, model: MLP, countries: list[str]):
        self.model = model.cpu().eval()
        self.countries = countries

    @torch.no_grad()
    def predict(self, embeddings: np.ndarray, image_ids: Sequence[str]) -> list[Prediction]:
        if len(embeddings) != len(image_ids):
            raise ValueError("embedding and image ID counts differ")
        logits = self.model(torch.as_tensor(np.asarray(embeddings), dtype=torch.float32))
        probs = torch.softmax(logits, dim=1).numpy()
        return [
            Prediction(
                image_id=image_id,
                country_probs=dict(zip(self.countries, row.tolist(), strict=True)),
            )
            for image_id, row in zip(image_ids, probs, strict=True)
        ]


class CoordinatePredictor:
    """J1-compatible latitude/longitude point predictor."""

    name = "coordinate_mlp"

    def __init__(self, model: MLP):
        self.model = model.cpu().eval()

    @torch.no_grad()
    def predict(self, embeddings: np.ndarray, image_ids: Sequence[str]) -> list[Prediction]:
        if len(embeddings) != len(image_ids):
            raise ValueError("embedding and image ID counts differ")
        outputs = self.model(torch.as_tensor(np.asarray(embeddings), dtype=torch.float32))
        coords = torch.tanh(outputs).numpy() * np.array([90.0, 180.0])
        return [
            Prediction(image_id=image_id, point=(float(row[0]), float(row[1])))
            for image_id, row in zip(image_ids, coords, strict=True)
        ]
