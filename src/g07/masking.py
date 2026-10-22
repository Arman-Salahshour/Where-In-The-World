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
    Create random rectangular masks matching the detected text
    regions in approximate area and shape.

    Attempts to place masks outside the original text regions.
    """
    from scipy.ndimage import label, find_objects

    text_mask = np.asarray(text_mask, dtype=bool)

    if text_mask.ndim != 2:
        raise ValueError("text_mask must be a 2D array")
    if attempts < 1:
        raise ValueError("attempts must be positive")

    height, width = text_mask.shape
    random_mask = np.zeros_like(text_mask)
    rng = np.random.default_rng(seed)

    if not text_mask.any():
        return random_mask

    labeled, _ = label(text_mask)

    for region in find_objects(labeled):
        if region is None:
            continue

        y_slice, x_slice = region
        box_h = y_slice.stop - y_slice.start
        box_w = x_slice.stop - x_slice.start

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

