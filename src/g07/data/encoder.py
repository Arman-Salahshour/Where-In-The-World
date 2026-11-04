"""Frozen GeoCLIP image encoder: loading it, preprocessing check,
embedding the images of a loader."""

import time
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

import g07.constants as C
from g07.data.osv5m import load_image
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
    """One image file -> (512,) numpy embedding, same preprocessing as the stored embeddings."""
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
