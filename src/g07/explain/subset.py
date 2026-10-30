"""A3: the fixed explainability subset of test images, and loaders over it."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

import g07.constants as C
from g07.utils import get_device

EXPLAIN_IDS_PATH = C.OUTPUT_DIR / "explain" / "explain_ids.csv"


def test_predictions(model, emb_set, countries, device=None):
    """
    Input:
        model: country head, embeddings (N, 512) -> logits (N, C)
        emb_set: EmbeddingSet restricted to the test split
        countries: country code per logit index
    Output:
        DataFrame with id, country, pred, correct (one row per image)
    """
    device = device or get_device()
    # list -> array, so it can be indexed with an array of class indices
    countries = np.asarray(countries)
    model = model.to(device)
    emb = torch.as_tensor(emb_set.embeddings, device=device, dtype=torch.float32)

    model.eval()
    with torch.no_grad():
        logits = model(emb)
        pred_ids = logits.argmax(dim=1)
        pred_countries = countries[pred_ids.cpu().numpy()]

    true_countries = np.asarray(emb_set.country)
    return pd.DataFrame(
        {
            "id": emb_set.ids,
            "country": true_countries,
            "pred": pred_countries,
            "correct": pred_countries == true_countries,
        }
    )


def select_explain(df, countries, n=900, seed=C.SEED):
    """
    Input:
        df: output of test_predictions
        countries: class list of the head; rows with other countries are dropped
        n: subset size, half correct and half wrong (the larger group fills a short one)
        seed: sampling seed
    Output:
        DataFrame with up to n rows (same columns as df), sorted by id
    """
    # sort first so the sample depends only on the seed, not on row order
    df = df.sort_values("id").reset_index(drop=True)
    df = df[df.country.isin(countries)]

    correct, incorrect = df[df.correct], df[~df.correct]

    k_correct = min(n // 2, len(correct))
    k_incorrect = min(n - k_correct, len(incorrect))
    k_correct = min(n - k_incorrect, len(correct))

    sub = pd.concat(
        [
            correct.sample(k_correct, random_state=seed),
            incorrect.sample(k_incorrect, random_state=seed),
        ]
    )

    sub = sub.sort_values("id").reset_index(drop=True)
    return sub


def save_explain_ids(sub, path=EXPLAIN_IDS_PATH):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(path, index=False)


def load_explain_ids(path=EXPLAIN_IDS_PATH):
    # ids are numeric strings; without dtype pandas reads them as int64
    return pd.read_csv(path, dtype={"id": str})


def subset_rows(sub, splits):
    """Rows of `splits` (load_splits) for the subset ids, in `sub` order."""
    test = splits[splits.split == "test"].reset_index(drop=True)
    idx = pd.Index(test.id).get_indexer(sub.id)
    if (idx < 0).any():
        raise ValueError(f"{(idx < 0).sum()} subset ids are not in the test split")
    return test.iloc[idx].reset_index(drop=True)


def subset_loader(sub, splits, batch_size=32, num_workers=4):
    """DataLoader of (image, id) over the subset, in `sub` order: image i is sub.iloc[i]."""
    from torch.utils.data import DataLoader

    from g07.data.osv5m import OSVDataset  # heavy import, only when images are needed

    dataset = OSVDataset(splits, "test")
    dataset.df = subset_rows(sub, splits)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def load_subset_images(sub, splits, batch_size=32, num_workers=4):
    """All subset images as one (N, 3, 224, 224) tensor in `sub` order (900 images: ~0.5 GB)."""
    loader = subset_loader(sub, splits, batch_size, num_workers)
    return torch.cat([images for images, _ in loader])


def load_original(row):
    """Original PIL image (RGB) of one splits row; works for extracted files and zip members."""
    from g07.data.osv5m import read_image

    return read_image(row["image_path"]).convert("RGB")
