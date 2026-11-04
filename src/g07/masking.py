"""Pixel-accurate text masking based on J1 bounding boxes."""

import math

import numpy as np
from PIL import Image, ImageFilter

from g07.interfaces import Box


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


def plan_metatext_crop(width, height, detections, margin_fraction=0.03,
                       edge_fraction=0.15):
    """
    Input:
        width: Original image width.
        height: Original image height.
        detections: OCR dictionaries with xyxy and is_metatext labels.
        margin_fraction: Additional vertical crop margin as a fraction of height.
        edge_fraction: Maximum distance from an image edge for cropping.
    Output:
        crop: Dictionary with crop coordinates and uncropped metatext regions.
    """
    if width < 1 or height < 1:
        raise ValueError("image dimensions must be positive")
    if not 0 <= margin_fraction < 1 or not 0 < edge_fraction < 0.5:
        raise ValueError("invalid crop margin or edge fraction")

    extra = math.ceil(height * margin_fraction)
    top_end = 0
    bottom_start = height
    remaining = []
    for detection in detections:
        if not detection.get("is_metatext", False):
            continue
        x0, y0, x1, y1 = detection["xyxy"]
        if y0 <= edge_fraction * height:
            top_end = max(top_end, min(height, math.ceil(y1) + extra))
        elif y1 >= (1 - edge_fraction) * height:
            bottom_start = min(bottom_start, max(0, math.floor(y0) - extra))
        else:
            remaining.append(detection)

    if top_end >= bottom_start:
        raise ValueError("metatext crops would remove the entire image")
    return {
        "crop_xyxy": [0, top_end, width, bottom_start],
        "remaining_metatext": remaining,
        "top_pixels": top_end,
        "bottom_pixels": height - bottom_start,
    }


def project_detections_to_crop(detections, crop_xyxy):
    """
    Input:
        detections: OCR detections in original pixel coordinates.
        crop_xyxy: [left, top, right, bottom] crop bounds.
    Output:
        boxes: OCR-box-compatible detections clipped to the cropped image.
    """
    left, top, right, bottom = crop_xyxy
    boxes = []
    for detection in detections:
        x0, y0, x1, y1 = detection["xyxy"]
        x0 = max(left, min(right, float(x0))) - left
        y0 = max(top, min(bottom, float(y0))) - top
        x1 = max(left, min(right, float(x1))) - left
        y1 = max(top, min(bottom, float(y1))) - top
        if x1 > x0 and y1 > y0:
            boxes.append({"xyxy": [x0, y0, x1, y1]})
    return boxes


def crop_and_mask_variants(image, detections, seed=42, mask_padding=3,
                           crop_margin=0.03, edge_fraction=0.15,
                           random_attempts=100):
    """
    Input:
        image: RGB NumPy image (height, width, 3).
        detections: OCR detections with metatext labels and boxes.
        seed: Image-specific random seed for reproducible controls.
        mask_padding: Padding in pixels for scene-text masks.
        crop_margin: Additional crop fraction around edge overlays.
        edge_fraction: Edge-proximity threshold for metatext cropping.
        random_attempts: Attempts to relocate each random mask region.
    Output:
        result: Image variants, crop bounds, and mask statistics.
    """
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be RGB (height, width, 3)")
    height, width = image.shape[:2]
    crop = plan_metatext_crop(
        width, height, detections, crop_margin, edge_fraction
    )
    x0, y0, x1, y1 = crop["crop_xyxy"]
    cropped = image[y0:y1, x0:x1].copy()
    # Mask scene text and any metatext that cannot safely be edge-cropped.
    to_mask = [
        detection for detection in detections
        if not detection.get("is_metatext", False)
        or detection in crop["remaining_metatext"]
    ]
    boxes = project_detections_to_crop(to_mask, crop["crop_xyxy"])
    text_mask = boxes_to_mask(
        cropped.shape[1], cropped.shape[0],
        [Box(xyxy=tuple(box["xyxy"]), label="text", score=1.0)
         for box in boxes],
        padding=mask_padding,
    )
    random_mask = random_area_matched_mask(
        text_mask, seed=np.random.default_rng(seed), attempts=random_attempts
    )
    random_fallback = False
    if random_mask.sum() != text_mask.sum():
        # A crowded image may have no room for same-shape random rectangles.
        # Fall back to exact area matching outside text when feasible.
        random_fallback = True
        rng = np.random.default_rng(seed)
        required = int(text_mask.sum())
        available = np.flatnonzero(~text_mask)
        if len(available) < required:
            available = np.arange(text_mask.size)
        chosen = rng.choice(available, size=required, replace=False)
        random_mask = np.zeros_like(text_mask)
        random_mask.flat[chosen] = True

    return {
        "original": image.copy(),
        "cropped": cropped,
        "text_removed": apply_blackout(cropped, text_mask),
        "random_masked": apply_blackout(cropped, random_mask),
        "crop_xyxy": crop["crop_xyxy"],
        "mask_xyxy": [box["xyxy"] for box in boxes],
        "top_pixels": crop["top_pixels"],
        "bottom_pixels": crop["bottom_pixels"],
        "text_mask_pixels": int(text_mask.sum()),
        "random_mask_pixels": int(random_mask.sum()),
        "random_mask_fallback": random_fallback,
        "random_mask_boxes_xyxy": (
            mask_component_boxes(random_mask) if not random_fallback else []
        ),
        "remaining_metatext_count": len(crop["remaining_metatext"]),
    }


def mask_component_boxes(mask):
    """
    Input:
        mask: 2D boolean NumPy array of occluded pixels.
    Output:
        boxes: Bounding rectangles of connected masked components.
    """
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError("mask must be two-dimensional")
    height, width = mask.shape
    visited = np.zeros_like(mask)
    boxes = []
    for y, x in zip(*np.where(mask)):
        if visited[y, x]:
            continue
        pending = [(int(y), int(x))]
        visited[y, x] = True
        min_x = max_x = int(x)
        min_y = max_y = int(y)
        while pending:
            current_y, current_x = pending.pop()
            min_x = min(min_x, current_x)
            max_x = max(max_x, current_x)
            min_y = min(min_y, current_y)
            max_y = max(max_y, current_y)
            for next_y, next_x in (
                (current_y - 1, current_x),
                (current_y + 1, current_x),
                (current_y, current_x - 1),
                (current_y, current_x + 1),
            ):
                if (0 <= next_y < height and 0 <= next_x < width
                        and mask[next_y, next_x] and not visited[next_y, next_x]):
                    visited[next_y, next_x] = True
                    pending.append((next_y, next_x))
        boxes.append([min_x, min_y, max_x + 1, max_y + 1])
    return boxes
