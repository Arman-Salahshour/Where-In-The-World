"""The country classifier: an MLP that maps an image embedding to a probability per country.

    CountryClassifier     the network, its output is a distribution over the countries
    ClassifierConfig      the settings that are tuned
    fit                   train on the train split, keep the epoch that is best on val
    score                 accuracy and log loss of a trained network on a split
    ClassifierPredictor   wraps a trained network as a Predictor of the shared interface
    save, load            the network on disk

The classes are the countries that occur in the train split. Images of other countries cannot be
named by the network. fit and score leave them out, the shared metric country_acc counts them as
wrong, so it can be a little lower than the accuracy of score.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from g07.interfaces import EmbeddingSet, Prediction

NAME = "country_classifier"


@dataclass(frozen=True)
class ClassifierConfig:
    """The settings of one training run. The defaults are the tuned ones."""

    width: int = 512 
    depth: int = 1 
    dropout: float = 0.2
    lr: float = 1e-3 
    weight_decay: float = 1e-2
    batch_size: int = 512
    epochs: int = 40
    label_smoothing: float = 0.05
    balance: float = 0.5 # 0 no class weights, 1 weight every country by 1 / frequency
    seed: int = 0


class CountryClassifier(nn.Module):
    """Embedding (N, D) to country logits (N, C). `countries` names the C classes."""

    def __init__(
        self,
        input_dim: int,
        countries: Sequence[str],
        width: int = 512,
        depth: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.countries = list(countries)
        self.shape = {
            "input_dim": input_dim,
            "countries": self.countries,
            "width": width,
            "depth": depth,
            "dropout": dropout,
        }
        layers: list[nn.Module] = [nn.LayerNorm(input_dim)]
        size = input_dim
        for _ in range(depth):
            layers += [nn.Linear(size, width), nn.GELU(), nn.Dropout(dropout)]
            size = width
        layers.append(nn.Linear(size, len(self.countries)))
        self.layers = nn.Sequential(*layers)

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        return self.layers(embeddings)


def _labelled(data: EmbeddingSet, countries: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """Embeddings and class index of the rows whose country is one of the classes."""
    index = {country: i for i, country in enumerate(countries)}
    keep = [i for i, country in enumerate(data.country) if country in index]
    labels = np.array([index[data.country[i]] for i in keep], dtype=np.int64)
    return data.embeddings[keep], labels


def _class_weights(labels: np.ndarray, n_classes: int, balance: float) -> torch.Tensor:
    """Weight (frequency ** -balance) per class, scaled so that the average image weighs 1."""
    counts = np.maximum(np.bincount(labels, minlength=n_classes), 1)
    weights = counts.astype(np.float64) ** -balance
    weights /= (weights * counts).sum() / counts.sum()
    return torch.as_tensor(weights, dtype=torch.float32)


@torch.no_grad()
def _score(model: CountryClassifier, embeddings, labels, device) -> dict[str, float]:
    model.eval()
    logits = model(torch.as_tensor(embeddings, dtype=torch.float32, device=device))
    target = torch.as_tensor(labels, device=device)
    return {
        "accuracy": (logits.argmax(dim=-1) == target).float().mean().item(),
        "log_loss": F.cross_entropy(logits, target).item(),
    }


def score(model: CountryClassifier, data: EmbeddingSet, device: str = "cpu") -> dict[str, float]:
    """Accuracy and log loss (nats) of the model on the rows whose country is a class."""
    inputs, labels = _labelled(data, model.countries)
    return _score(model.to(device), inputs, labels, device)


def fit(
    train: EmbeddingSet,
    val: EmbeddingSet,
    config: ClassifierConfig | None = None,
    device: str | None = None,
) -> tuple[CountryClassifier, list[dict]]:
    """Train on the train split and return the network of the epoch with the best val accuracy.

    The second result has one dict per epoch (train_loss and the val scores) for learning curves.
    """
    config = config or ClassifierConfig()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(config.seed)
    countries = sorted({country for country in train.country if country})
    inputs, labels = _labelled(train, countries)
    val_inputs, val_labels = _labelled(val, countries)
    if len(inputs) == 0 or len(val_inputs) == 0:
        raise ValueError("train and val need rows with a country that occurs in train")
    x = torch.as_tensor(inputs, dtype=torch.float32, device=device)
    y = torch.as_tensor(labels, device=device)
    weights = _class_weights(labels, len(countries), config.balance).to(device)

    model = CountryClassifier(x.shape[1], countries, config.width, config.depth, config.dropout).to(
        device
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    steps = -(-len(x) // config.batch_size)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=config.lr, total_steps=config.epochs * steps, pct_start=0.1
    )
    shuffle = torch.Generator().manual_seed(config.seed)

    history, best_accuracy, best_state = [], -1.0, None
    for epoch in range(config.epochs):
        model.train()
        order = torch.randperm(len(x), generator=shuffle).to(device)
        total = 0.0
        for start in range(0, len(x), config.batch_size):
            batch = order[start : start + config.batch_size]
            loss = F.cross_entropy(
                model(x[batch]), y[batch], weight=weights, label_smoothing=config.label_smoothing
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            total += loss.item() * len(batch)
        scores = {f"val_{k}": v for k, v in _score(model, val_inputs, val_labels, device).items()}
        history.append({"epoch": epoch + 1, "train_loss": total / len(x), **scores})
        if scores["val_accuracy"] > best_accuracy:
            best_accuracy = scores["val_accuracy"]
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model.cpu().eval(), history


class ClassifierPredictor:
    """The network as a Predictor of the shared interface: a probability for every country."""

    name = NAME

    def __init__(self, model: CountryClassifier):
        self.model = model.cpu().eval()

    @torch.no_grad()
    def predict(self, embeddings: np.ndarray, image_ids: Sequence[str]) -> list[Prediction]:
        if len(embeddings) != len(image_ids):
            raise ValueError("embedding and image ID counts differ")
        logits = self.model(torch.as_tensor(np.asarray(embeddings), dtype=torch.float32))
        probs = F.softmax(logits, dim=-1).numpy()
        return [
            Prediction(
                image_id=image_id,
                country_probs=dict(zip(self.model.countries, map(float, row), strict=True)),
            )
            for image_id, row in zip(image_ids, probs, strict=True)
        ]


def save(model: CountryClassifier, path: str | Path) -> None:
    torch.save({"state_dict": model.state_dict(), "shape": model.shape}, path)


def load(path: str | Path) -> CountryClassifier:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = CountryClassifier(**checkpoint["shape"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval()
