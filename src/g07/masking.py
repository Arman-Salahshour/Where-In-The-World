"""Pixel-accurate text masking based on J1 bounding boxes."""

import math

import numpy as np
from PIL import Image, ImageFilter


def boxes_to_mask(width, height, boxes, padding=0):
    """
    Input:
        width: original image width in pixels
        height: original image height in pixels
        boxes: sequence of J1 Box objects
        padding: extra pixels surrounding each detected box
    Output:
        mask: boolean array with shape (height, width)
    """
    if padding < 0:
        raise ValueError("padding must be non-negative")

    mask = np.zeros((height, width), dtype=bool)
    for box in boxes:
        x0, y0, x1, y1 = box.xyxy
        left = max(0, math.floor(x0 - padding))
        top = max(0, math.floor(y0 - padding))
        right = min(width, math.ceil(x1 + padding))
        bottom = min(height, math.ceil(y1 + padding))
        mask[top:bottom, left:right] = True
    return mask


def apply_blackout(image, mask):
    """
    Input:
        image: RGB NumPy image
        mask: boolean array marking pixels to remove
    Output:
        result: new image with masked pixels set to black
    """
    if image.shape[:2] != mask.shape:
        raise ValueError("mask must match image height and width")
    result = image.copy()
    result[mask] = 0
    return result


def apply_blur(image, mask, radius=9):
    """
    Input:
        image: RGB uint8 NumPy image
        mask: boolean array marking pixels to blur
        radius: Gaussian blur radius in pixels
    Output:
        result: new image with only masked pixels blurred
    """
    if image.shape[:2] != mask.shape:
        raise ValueError("mask must match image height and width")
    if radius <= 0:
        raise ValueError("radius must be positive")
    blurred = np.asarray(Image.fromarray(image).filter(ImageFilter.GaussianBlur(radius)))
    result = image.copy()
    result[mask] = blurred[mask]
    return result




def random_area_matched_mask(text_mask, seed=42, attempts=100):
    """
    Create random rectangular masks with approximately the
    same area and shape as detected text regions.

    Attempts to avoid overlapping the original text regions.
    """
    text_mask = np.asarray(text_mask, dtype=bool)

    if text_mask.ndim != 2:
        raise ValueError("text_mask must be a 2D boolean array")
    if attempts < 1:
        raise ValueError("attempts must be positive")

    height, width = text_mask.shape
    random_mask = np.zeros_like(text_mask, dtype=bool)
    rng = np.random.default_rng(seed)

    if not text_mask.any():
        return random_mask

    # Find rectangular regions using connected pixels.
    visited = np.zeros_like(text_mask)
    regions = []

    for y, x in zip(*np.where(text_mask)):
        if visited[y, x]:
            continue

        stack = [(int(y), int(x))]
        visited[y, x] = True
        pixels = []

        while stack:
            cy, cx = stack.pop()
            pixels.append((cy, cx))

            for ny, nx in (
                (cy - 1, cx), (cy + 1, cx),
                (cy, cx - 1), (cy, cx + 1),
            ):
                if (
                    0 <= ny < height
                    and 0 <= nx < width
                    and text_mask[ny, nx]
                    and not visited[ny, nx]
                ):
                    visited[ny, nx] = True
                    stack.append((ny, nx))

        ys, xs = zip(*pixels)
        regions.append((
            max(ys) - min(ys) + 1,
            max(xs) - min(xs) + 1,
        ))

    # Place larger rectangles first.
    regions.sort(key=lambda r: r[0] * r[1], reverse=True)

    for box_h, box_w in regions:
        for _ in range(attempts):
            y = int(rng.integers(0, height - box_h + 1))
            x = int(rng.integers(0, width - box_w + 1))

            area = np.s_[y:y + box_h, x:x + box_w]

            if text_mask[area].any():
                continue

            if random_mask[area].any():
                continue

            random_mask[area] = True
            break

    return random_mask
