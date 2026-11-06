"""Attribution methods. Every method gives one (16, 16) patch map per image through `attribute`.

    grad, grad_x_input  plain input gradient of the target logit (B1)
    smoothgrad          gradient averaged over noisy copies of the image
    ig                  Integrated Gradients, straight path blurred image -> image
    shapley             Monte-Carlo Shapley values of image regions, absent = blurred

grad and smoothgrad maps are magnitudes (>= 0). ig and shapley maps are signed:
positive supports the class, negative argues against it.

The model is a GeoClassifier (target = class, score = logit) or a GeoLocator (target = location
as a unit vector, score = log p of the flow); both have score(x, targets) and predict(x).
Step-by-step versions: notebooks/04_explain.ipynb and 06_attribution.ipynb.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

import g07.constants as C
from g07.explain.faithfulness import baseline_images

METHODS = ("grad", "grad_x_input", "smoothgrad", "ig", "shapley")
# the methods compared in A5-A7; grad_x_input stays a B1 option
A5_METHODS = ("grad", "smoothgrad", "ig", "shapley")


def saliency(model, images, targets=None, method="grad"):
    """
    Input:
        model: pixels (B, 3, H, W) -> logits (B, C)
        images: (B, 3, H, W) in [0, 1]
        targets: class index per image; default is the predicted class
        method: "grad" (max |d logit / dx| over RGB) or "grad_x_input" (|d logit / dx * x|)
    Output:
        heatmaps: raw maps (B, H, W) as a NumPy array, normalize only for plotting
        targets: (B,) class indices that were explained
    """
    device = next(model.parameters()).device
    images = images.to(device).clone().requires_grad_(True)

    if targets is None:
        with torch.no_grad():
            targets = model.predict(images)
    targets = torch.as_tensor(targets, device=device)

    # each score depends only on its own image, so one backward pass gives every gradient
    scores = model.score(images, targets).sum()
    (grads,) = torch.autograd.grad(scores, images)

    if method == "grad":
        grads = grads.abs().amax(dim=1)
    elif method == "grad_x_input":
        grads = (grads * images).abs().amax(dim=1)
    else:
        raise ValueError(f"unknown method {method!r}")

    return grads.detach().cpu().numpy(), targets.cpu()


def smoothgrad(model, images, targets=None, n=16, sigma=0.15, seed=C.SEED):
    """
    Input:
        images: (B, 3, H, W) in [0, 1]
        targets: class per image; default is the predicted class of the clean image
        n: number of noisy copies; sigma: noise std in pixel units
    Output:
        heatmaps: (B, H, W) mean saliency over the n noisy copies, NumPy
        targets: (B,) class indices that were explained
    """
    device = next(model.parameters()).device
    images = images.to(device)
    b, c, h, w = images.shape

    # fix the explained class on the clean images; every noisy copy explains this class
    if targets is None:
        with torch.no_grad():
            targets = model.predict(images)

    # seeded noise on the model's device: same seed -> same maps
    g = torch.Generator(device=device).manual_seed(seed)
    smooth_heatmap = np.zeros((b, h, w), dtype=np.float32)
    for _ in range(n):
        noise = torch.randn(images.shape, generator=g, device=device) * sigma
        heat, t = saliency(model, (images + noise).clamp(0, 1), targets=targets)
        smooth_heatmap += heat / n

    return smooth_heatmap, t


def integrated_gradients(model, images, targets=None, steps=256):
    """
    Input:
        images: (B, 3, H, W) in [0, 1]
        targets: class per image; default is the predicted class of the real image
        steps: points on the path, midpoint rule. 256 keeps the completeness error < 5% on
            GeoCLIP (the logit jumps on very blurred images, see notebook 06)
    Output:
        heatmaps: (B, H, W) signed, summed over RGB. Per image they add up to
            logit(image) - logit(blurred image)
        targets: (B,) class indices that were explained
    """
    device = next(model.parameters()).device
    images = images.to(device)

    if targets is None:
        with torch.no_grad():
            targets = model.predict(images)
    targets = torch.as_tensor(targets, device=device)

    # same blurred image as the insertion baseline
    _, baselines = baseline_images(images)

    # midpoints of `steps` equal intervals in [0, 1]
    alphas = (torch.arange(steps, device=device) + 0.5) / steps
    mean_grad = torch.zeros_like(images)

    for alpha in alphas:
        # interpolate between baselines and original image
        interpolated = baselines + alpha * (images - baselines)
        interpolated.requires_grad_(True)
        scores = model.score(interpolated, targets).sum()
        (grads,) = torch.autograd.grad(scores, interpolated)
        mean_grad += grads / steps

    # signed, summed over RGB: completeness holds for this sum
    attributions = ((images - baselines) * mean_grad).sum(dim=1)
    return attributions.detach().cpu().numpy(), targets.cpu()


def shapley(model, images, targets=None, n_perm=32, grid=8, seed=C.SEED, chunk=128):
    """
    Monte-Carlo Shapley values. The players are a grid x grid set of image regions; a region
    that is absent is blurred, and the value of a set of regions is the target logit.

    Input:
        images: (B, 3, H, W) in [0, 1]
        targets: class per image; default is the predicted class
        n_perm: random orderings of the players per image
        grid: players per side; 8 gives 64 regions of 2x2 ViT patches
        chunk: images per forward pass
    Output:
        values: (B, grid, grid) Shapley value per region. Per image they add up to
            logit(image) - logit(blurred image), for any n_perm
        targets: (B,) class indices that were explained
    Cost: n_perm * (grid * grid + 1) forward passes per image.
    """
    device = next(model.parameters()).device
    images = images.to(device)
    b, c, h, w = images.shape
    n = grid * grid

    if targets is None:
        with torch.no_grad():
            targets = model.predict(images)
    targets = torch.as_tensor(targets).cpu()

    _, baselines = baseline_images(images)
    g = torch.Generator().manual_seed(seed)
    values = torch.zeros(b, n)
    ks = torch.arange(n + 1)

    for i in range(b):
        # perms[p, k] = player at position k of ordering p; ranks[p, j] = position of player j
        perms = torch.stack([torch.randperm(n, generator=g) for _ in range(n_perm)])
        ranks = torch.argsort(perms, dim=1)

        # step k of ordering p: the first k players are present (k = 0: blurred, k = n: image)
        present = ranks[:, None, :] < ks[None, :, None]
        masks = present.view(-1, 1, grid, grid)
        masks = masks.repeat_interleave(h // grid, dim=-2).repeat_interleave(w // grid, dim=-1)

        scores = []
        # no_grad, not inference_mode: the flow's divergence needs forward-mode autodiff
        with torch.no_grad():
            for m in masks.split(chunk):
                x = torch.where(m.to(device), images[i], baselines[i])
                scores.append(model.score(x, targets[i]).float().cpu())
        v = torch.cat(scores).view(n_perm, n + 1)

        # the player added at step k gains v[k + 1] - v[k]; average over the orderings
        gains = v[:, 1:] - v[:, :-1]
        values[i].scatter_add_(0, perms.flatten(), gains.flatten() / n_perm)

    return values.view(b, grid, grid).numpy(), targets


def get_patches(heatmap, patch=14):
    """Pixel maps (B, H, W) -> patch maps (B, H/patch, W/patch), mean over each ViT patch."""
    heatmap = torch.as_tensor(heatmap, dtype=torch.float32)
    # (B, H, W) -> (B, 1, H, W): explicit channel axis for avg_pool2d
    scores = nn.functional.avg_pool2d(heatmap[:, None], patch)
    return scores[:, 0].numpy()


def regions_to_patches(values, grid=16):
    """Region maps (B, g, g) -> patch maps (B, grid, grid). Each region's value is split equally
    over its patches, so the total per image stays the same."""
    factor = grid // values.shape[-1]
    patches = np.repeat(np.repeat(values, factor, axis=-2), factor, axis=-1)
    return patches / factor**2


def attribute(model, images, targets=None, method="grad", **kwargs):
    """
    Input:
        method: one of METHODS
        kwargs: method options, e.g. n and sigma for smoothgrad, steps for ig, n_perm for shapley
    Output:
        maps: patch maps (B, 16, 16) as a NumPy array
        targets: (B,) class indices that were explained
    """
    if method in ("grad", "grad_x_input"):
        heatmap, targets = saliency(model, images, targets=targets, method=method)
    elif method == "smoothgrad":
        heatmap, targets = smoothgrad(model, images, targets=targets, **kwargs)
    elif method == "ig":
        heatmap, targets = integrated_gradients(model, images, targets=targets, **kwargs)
    elif method == "shapley":
        values, targets = shapley(model, images, targets=targets, **kwargs)
        return regions_to_patches(values), targets
    else:
        raise ValueError(f"unknown method {method!r}")
    return get_patches(heatmap), targets


def attribute_loader(model, loader, method="grad", targets=None, **kwargs):
    """
    attribute over a DataLoader, one batch at a time.
    targets: optional (N,) class per image in loader order; default is the predicted class.
    Returns maps (N, 16, 16), images (N, 3, H, W), targets (N,).
    """
    images, maps, out = [], [], []
    start = 0
    for batch in loader:
        x = batch[0]
        t = None if targets is None else targets[start : start + len(x)]
        start += len(x)
        m, t = attribute(model, x, targets=t, method=method, **kwargs)
        images.append(x)
        maps.append(m)
        out.append(torch.as_tensor(t).cpu())
    return np.concatenate(maps), torch.cat(images), torch.cat(out)
