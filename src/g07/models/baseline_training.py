"""Training loop of the small CPU baselines (country classifier and coordinate regressor).

`train_model` fits an MLP with Adam, optional mini batches, early stopping on a val set and
verbose logging. `val_sets` builds the val inputs and targets in the format it expects.
Coordinates are trained scaled to [-1, 1] with COORD_SCALE, so a tanh output covers the globe.
"""

import copy

import numpy as np
import torch
from torch import nn

from g07.interfaces import EmbeddingSet
from g07.location.sphere import haversine_km
from g07.models.baselines import MLP

COORD_SCALE = np.array([90.0, 180.0])


def _median_km(outputs: torch.Tensor, targets: torch.Tensor) -> float:
    km = haversine_km(targets.numpy() * COORD_SCALE, outputs.numpy() * COORD_SCALE)
    return float(np.median(km))


@torch.no_grad()
def _evaluate(model, inputs, targets, loss_fn, classification) -> tuple[float, str, float]:
    """(loss, readable metric, selection score) on the full (inputs, targets), in eval mode.

    Readable metric: accuracy (classifier) or median error in km (regressor).
    Selection score for early stopping, lower is better: val loss (classifier), median km
    (regressor).
    """
    was_training = model.training
    model.eval()
    outputs = model(torch.as_tensor(inputs, dtype=torch.float32))
    if not classification:
        outputs = torch.tanh(outputs)
    loss = loss_fn(outputs, targets).item()
    model.train(was_training)
    if classification:
        return loss, f"acc {(outputs.argmax(1) == targets).float().mean():.3f}", loss
    km = _median_km(outputs, targets)
    return loss, f"median {km:7.0f} km", km


def _log_epoch(model, epoch, epochs, features, targets, loss_fn, classification, val):
    """One line per logged epoch: train loss + metric, and the same on val if given."""
    loss, metric, _ = _evaluate(model, features, targets, loss_fn, classification)
    line = f"  epoch {epoch + 1:4d}/{epochs}  train loss {loss:.4f}  {metric}"
    if val is not None:
        val_loss, val_metric, _ = _evaluate(model, val[0], val[1], loss_fn, classification)
        line += f"  |  val loss {val_loss:.4f}  {val_metric}"
    print(line)


def val_sets(data: EmbeddingSet, countries: list[str]) -> tuple:
    """Val inputs/targets in the training format. Only built with --verbose or --early-stopping."""
    val = data.select("val")
    if not len(val):
        return None, None
    keep = [i for i, c in enumerate(val.country) if c in countries]  # unseen countries: no logit
    country_val = None
    if keep:
        labels = torch.tensor([countries.index(val.country[i]) for i in keep], dtype=torch.long)
        country_val = (val.embeddings[keep], labels)
    print(
        f"val: {len(val)} images, {len(val) - len(keep)} with a country unseen in train (skipped)"
    )
    ok = np.flatnonzero(np.isfinite(val.lat) & np.isfinite(val.lon))
    coords = np.column_stack((val.lat[ok], val.lon[ok])) / COORD_SCALE
    coord_val = (val.embeddings[ok], torch.tensor(coords, dtype=torch.float32)) if len(ok) else None
    return country_val, coord_val


def train_model(
    model: MLP,
    inputs: np.ndarray,
    targets: torch.Tensor,
    epochs: int,
    learning_rate: float,
    classification: bool,
    verbose: bool = False,
    val: tuple[np.ndarray, torch.Tensor] | None = None,
    log_every: int = 10,
    batch_size: int = 0,
    weight_decay: float = 0.0,
    early_stopping: bool = False,
    patience: int = 0,
) -> MLP:
    """Fit a small neural network on CPU. Defaults reproduce the original full-batch Adam run.

    verbose: print train loss and metric (accuracy or median km) every `log_every` epochs,
    plus the same on `val` = (inputs, targets) if given, to see under- or overfitting.
    batch_size: 0 = full batch (one step per epoch), else shuffled mini-batches of this size.
    weight_decay: > 0 switches Adam to AdamW with this decoupled weight decay.
    early_stopping: score `val` after every epoch and restore the best weights at the end
    (val loss for the classifier, val median km for the regressor). patience > 0 also stops
    training after that many epochs without improvement.
    The chosen epoch is stored in model.train_info.
    """
    model.train()
    features = torch.as_tensor(inputs, dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss() if classification else nn.MSELoss()
    optimizer_cls = torch.optim.AdamW if weight_decay > 0 else torch.optim.Adam
    optimizer = optimizer_cls(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    n = len(features)
    step = batch_size if 0 < batch_size < n else n
    if early_stopping and val is None:
        print("  early stopping needs a val split: training without it")
        early_stopping = False
    if verbose:
        kind = "country classifier" if classification else "coordinate regressor"
        n_params = sum(p.numel() for p in model.parameters())
        print(f"{kind}: {n} train images, {n_params:,} params, {-(-n // step)} steps per epoch")
        if classification:
            majority = torch.bincount(targets).max().item() / len(targets)
            print(f"  majority-class train accuracy (the bar to beat): {majority:.3f}")

    best_score, best_state, best_epoch, waited = float("inf"), None, epochs - 1, 0
    for epoch in range(epochs):
        order = torch.randperm(n) if step < n else torch.arange(n)
        for start in range(0, n, step):
            idx = order[start : start + step]
            optimizer.zero_grad()
            outputs = model(features[idx])
            if not classification:
                outputs = torch.tanh(outputs)
            loss = loss_fn(outputs, targets[idx])
            loss.backward()
            optimizer.step()

        stop = False
        if early_stopping:
            _, _, score = _evaluate(model, val[0], val[1], loss_fn, classification)
            if score < best_score:
                best_score, best_epoch, waited = score, epoch, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                waited += 1
                stop = patience > 0 and waited >= patience
        if verbose and (epoch % log_every == 0 or epoch == epochs - 1 or stop):
            _log_epoch(model, epoch, epochs, features, targets, loss_fn, classification, val)
        if stop:
            if verbose:
                print(f"  stopped: no val improvement for {patience} epochs")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
        if verbose:
            unit = "loss" if classification else "median km"
            print(f"  restored best epoch {best_epoch + 1} (val {unit} {best_score:.4g})")
    model.train_info = {"epochs_run": epoch + 1, "best_epoch": best_epoch + 1}
    return model.eval()
