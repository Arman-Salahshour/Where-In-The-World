"""Frozen GeoCLIP image encoder: embed the sample and store it as an interfaces.EmbeddingSet."""

import json
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

import g07.constants as C
import g07.interfaces as I
from g07.data.osv5m import load_image, make_loader
from g07.utils import get_device


class GeoEncoder(nn.Module):
    """GeoCLIP image tower with CLIP normalization built in.
    Input: (B, 3, 224, 224) in [0, 1]. Output: (B, 512). Weights are frozen,
    but gradients still flow to the input (set x.requires_grad_(True) for saliency)."""

    def __init__(self, image_encoder):
        super().__init__()
        self.image_encoder = image_encoder
        self.register_buffer("mean", torch.tensor(C.CLIP_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(C.CLIP_STD).view(1, 3, 1, 1))
        self.requires_grad_(False)
        self.eval()

    def forward(self, x):
        return self.image_encoder((x - self.mean) / self.std)


def load_geo_encoder(device=None):
    from geoclip import GeoCLIP  # heavy import, only when the model is needed

    return GeoEncoder(GeoCLIP().image_encoder).to(device or get_device())


def check_preprocessing(encoder, path):
    """Cosine similarity of our torch preprocessing vs. GeoCLIP's own PIL one. Expect > 0.99."""
    device = next(encoder.parameters()).device
    image = Image.open(path).convert("RGB")
    with torch.inference_mode():
        ref = encoder.image_encoder(encoder.image_encoder.preprocess_image(image).to(device))
        mine = torch.from_numpy(embed_image(encoder, path)).unsqueeze(0).to(device)
    return F.cosine_similarity(ref, mine).item()


def embed_image(encoder, path):
    """One image file (512,) numpy embedding , sampe preprocessing as the stored sample."""
    device = next(encoder.parameters()).device
    with torch.inference_mode():
        return encoder(load_image(path).unsqueeze(0).to(device))[0].cpu().numpy()


def geo_encoding(model, loader):
    """Embed every image in the loader.
    Returns {'embeddings': (N, 512), 'ids': [...], 'seconds_per_image': float}."""
    device = next(model.parameters()).device
    embd_dict = defaultdict(list)

    if device.type == "cuda":
        torch.cuda.synchronize()  # CUDA is async: sync before reading the clock
    start = time.perf_counter()

    model.eval()
    with torch.inference_mode():
        for images, ids in loader:
            images = images.to(device, non_blocking=True)
            embeddings = model(images)
            embd_dict["embeddings"].append(embeddings.cpu())
            embd_dict["ids"] += ids

    if device.type == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - start

    embd_dict["embeddings"] = torch.cat(embd_dict["embeddings"])
    embd_dict["seconds_per_image"] = seconds / len(embd_dict["ids"])

    return embd_dict


def to_embedding_set(outs, splits):
    """{split: geo_encoding output} + splits table -> one EmbeddingSet (the shared contract)."""
    ids, embeddings, metas = [], [], []
    for split, out in outs.items():
        ids += out["ids"]
        embeddings.append(out["embeddings"].numpy())
        metas.append(splits[splits.split == split].set_index("id").loc[out["ids"]])
    meta = np.concatenate([m[["latitude", "longitude"]].to_numpy() for m in metas])
    return I.EmbeddingSet(
        ids=ids,
        embeddings=np.concatenate(embeddings),
        lat=meta[:, 0],
        lon=meta[:, 1],
        country=[c for m in metas for c in m.country.fillna("")],  # unknown -> "" (contract)
        split=[s for m in metas for s in m.split],
    )


def embed_sample(encoder, splits, batch_size=C.BATCH_SIZE, num_workers=None):
    """Embed all splits. Returns (EmbeddingSet, run info with the runtime per split)."""
    outs = {
        s: geo_encoding(encoder, make_loader(splits, s, batch_size, num_workers=num_workers))
        for s in I.SPLITS
    }
    info = {
        "encoder": "GeoCLIP image_encoder (frozen), raw output, not L2-normalized",
        "preprocessing": "resize 224 bicubic, center crop 224, CLIP mean/std",
        "device": str(next(encoder.parameters()).device),
        "batch_size": batch_size,
        "seed": C.SEED,
        "n": {s: len(o["ids"]) for s, o in outs.items()},
        "seconds_per_image": {s: o["seconds_per_image"] for s, o in outs.items()},
    }
    return to_embedding_set(outs, splits), info


def save_embeddings(emb, info, path=C.EMBEDDINGS_PATH):
    """output/embeddings/geoclip.npz (EmbeddingSet) + geoclip.json (how it was made)."""
    emb.save(path)
    path.with_suffix(".json").write_text(json.dumps(info, indent=2))
