"""Pixel-accurate text masking based on J1 bounding boxes."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
from PIL import ImageFilter




def stable_seed(image_id, seed):
    """
    Input:
        image_id: Stable image identifier.
        seed: Global random seed.
    Output:
        value: Deterministic per-image seed.
    """
    payload = f"{seed}:{image_id}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def load_ocr_annotations(path):
    """
    Input:
        path: OCR JSON file containing image IDs and detections.
    Output:
        annotations: Dictionary indexed by image ID.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    annotations = {}
    for record in data:
        image_id = str(record["image_id"])
        if image_id in annotations:
            raise ValueError(f"duplicate OCR detections for {image_id}")
        for detection in record["detections"]:
            if "xyxy" not in detection or "is_metatext" not in detection:
                raise ValueError(f"invalid OCR detection for {image_id}")
        annotations[image_id] = record
    return annotations


def load_ocr_detections(path):
    """
    Input:
        path: OCR annotation JSON file.
    Output:
        detections: Dictionary of OCR detections indexed by image ID.
    """
    return {
        image_id: record["detections"]
        for image_id, record in load_ocr_annotations(path).items()
    }


def load_rgb_image(path):
    """
    Input:
        path: Path to an existing image.
    Output:
        image: RGB NumPy array.
    """
    with Image.open(path) as opened:
        return np.asarray(opened.convert("RGB"))


def image_dimensions(path, row=None, annotation=None):
    """
    Input:
        path: Path to an existing image.
        row: Optional metadata row with width and height fields.
        annotation: Optional OCR record with width and height fields.
    Output:
        dimensions: Width and height, preferring cached metadata.
    """
    for source in (annotation, row):
        if source is None:
            continue
        width = source.get("width")
        height = source.get("height")
        if width is not None and height is not None:
            try:
                width = int(width)
                height = int(height)
            except (ValueError, TypeError, OverflowError):
                continue
            if width > 0 and height > 0:
                return width, height
    with Image.open(path) as opened:
        return opened.size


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
    mask = np.zeros((height, width), dtype=bool)
    for x0, y0, x1, y1 in _padded_rectangles(
        width, height, boxes, padding
    ):
        mask[y0:y1, x0:x1] = True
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




def _padded_rectangles(width, height, boxes, padding):
    """
    Input:
        width: Image width in pixels.
        height: Image height in pixels.
        boxes: OCR box dictionaries with xyxy coordinates.
        padding: Pixel margin around every box.
    Output:
        rectangles: Clipped integer rectangles in xyxy form.
    """
    if padding < 0:
        raise ValueError("padding must be non-negative")
    rectangles = []
    for box in boxes:
        x0, y0, x1, y1 = (
            box["xyxy"] if isinstance(box, dict) else box.xyxy
        )
        rectangle = (
            max(0, math.floor(x0 - padding)),
            max(0, math.floor(y0 - padding)),
            min(width, math.ceil(x1 + padding)),
            min(height, math.ceil(y1 + padding)),
        )
        if rectangle[2] > rectangle[0] and rectangle[3] > rectangle[1]:
            rectangles.append(rectangle)
    return rectangles


def _overlap(first, second):
    """
    Input:
        first: Integer xyxy rectangle.
        second: Integer xyxy rectangle.
    Output:
        overlaps: Whether the rectangles share at least one pixel.
    """
    return (
        first[0] < second[2]
        and second[0] < first[2]
        and first[1] < second[3]
        and second[1] < first[3]
    )


def _rectangle_groups(rectangles):
    """
    Input:
        rectangles: Padded source rectangles in xyxy form.
    Output:
        groups: Connected sets of overlapping source rectangles.
    """
    pending = set(range(len(rectangles)))
    groups = []
    while pending:
        initial = min(pending)
        pending.remove(initial)
        group = [initial]
        queue = [initial]
        while queue:
            current = queue.pop()
            connected = {
                other for other in pending
                if _overlap(rectangles[current], rectangles[other])
            }
            pending.difference_update(connected)
            queue.extend(sorted(connected))
            group.extend(sorted(connected))
        groups.append(sorted(group))
    return groups


def random_rectangular_mask(width, height, rectangles, seed=42, attempts=100):
    """
    Input:
        width: Image width in pixels.
        height: Image height in pixels.
        rectangles: Clipped OCR rectangles after padding in xyxy form.
        seed: Integer or NumPy random generator.
        attempts: Maximum relocation attempts per overlapping box group.
    Output:
        result: Random boolean mask and relocated original-shape rectangles.
    """
    if attempts < 1:
        raise ValueError("attempts must be positive")
    if width < 1 or height < 1:
        raise ValueError("image dimensions must be positive")

    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    forbidden = np.zeros((height, width), dtype=bool)
    for x0, y0, x1, y1 in rectangles:
        forbidden[y0:y1, x0:x1] = True

    relocated = np.zeros_like(forbidden)
    placed_boxes = []
    groups = _rectangle_groups(rectangles)
    groups.sort(
        key=lambda group: -(
            max(rectangles[i][2] for i in group)
            - min(rectangles[i][0] for i in group)
        ) * (
            max(rectangles[i][3] for i in group)
            - min(rectangles[i][1] for i in group)
        )
    )

    for group in groups:
        left = min(rectangles[i][0] for i in group)
        top = min(rectangles[i][1] for i in group)
        right = max(rectangles[i][2] for i in group)
        bottom = max(rectangles[i][3] for i in group)
        box_width = right - left
        box_height = bottom - top
        shape = np.zeros((box_height, box_width), dtype=bool)
        for index in group:
            x0, y0, x1, y1 = rectangles[index]
            shape[y0 - top:y1 - top, x0 - left:x1 - left] = True

        for _ in range(attempts):
            x = int(rng.integers(0, width - box_width + 1))
            y = int(rng.integers(0, height - box_height + 1))
            destination = np.s_[y:y + box_height, x:x + box_width]
            if np.any(forbidden[destination] & shape):
                continue
            if np.any(relocated[destination] & shape):
                continue
            relocated[destination] |= shape
            dx = x - left
            dy = y - top
            for index in group:
                x0, y0, x1, y1 = rectangles[index]
                placed_boxes.append([x0 + dx, y0 + dy, x1 + dx, y1 + dy])
            break

    return relocated, placed_boxes


def random_area_matched_mask(text_mask, seed=42, attempts=100):
    """
    Input:
        text_mask: Existing two-dimensional boolean mask (legacy API).
        seed: Integer or NumPy random generator.
        attempts: Relocation attempts per component.
    Output:
        random_mask: Random rectangles derived from connected components.
    """
    text_mask = np.asarray(text_mask, dtype=bool)
    if text_mask.ndim != 2:
        raise ValueError("text_mask must be a 2D boolean array")
    height, width = text_mask.shape
    rectangles = mask_component_boxes(text_mask)
    random_mask, _ = random_rectangular_mask(
        width, height, rectangles, seed=seed, attempts=attempts
    )
    return random_mask


def _box_gap(first, second):
    """
    Input:
        first: First OCR box in xyxy coordinates.
        second: Second OCR box in xyxy coordinates.
    Output:
        gaps: Horizontal and vertical separation between the two boxes.
    """
    ax0, ay0, ax1, ay1 = first
    bx0, by0, bx1, by1 = second
    horizontal = max(0.0, bx0 - ax1, ax0 - bx1)
    vertical = max(0.0, by0 - ay1, ay0 - by1)
    return horizontal, vertical


def _nearby_components(
    detections,
    width,
    height,
    horizontal_gap_fraction,
    vertical_gap_fraction,
):
    """
    Input:
        detections: OCR dictionaries with bounding boxes in xyxy format.
        width: Image width in pixels.
        height: Image height in pixels.
        horizontal_gap_fraction: Maximum horizontal gap relative to width.
        vertical_gap_fraction: Maximum vertical gap relative to height.
    Output:
        components: Lists of connected OCR detection indices.
    """
    pending = set(range(len(detections)))
    components = []

    while pending:
        initial = min(pending)
        pending.remove(initial)
        component = {initial}
        queue = [initial]

        while queue:
            current = queue.pop()
            nearby = set()
            for other in pending:
                horizontal, vertical = _box_gap(
                    detections[current]["xyxy"], detections[other]["xyxy"]
                )
                if (
                    horizontal <= horizontal_gap_fraction * width
                    and vertical <= vertical_gap_fraction * height
                ):
                    nearby.add(other)
            pending.difference_update(nearby)
            component.update(nearby)
            queue.extend(sorted(nearby))

        components.append(sorted(component))

    return components


def refine_metatext_labels(
    detections,
    width,
    height,
    horizontal_gap_fraction=0.12,
    vertical_gap_fraction=0.06,
    metatext_edge_fraction=0.30,
):
    """
    Input:
        detections: OCR records with original is_metatext classifications.
        width: Image width in pixels.
        height: Image height in pixels.
        horizontal_gap_fraction: Maximum horizontal box gap relative to width.
        vertical_gap_fraction: Maximum vertical box gap relative to height.
        metatext_edge_fraction: Maximum top/bottom region for full box containment.
    Output:
        refined: Copies of detections with refined region_type labels.
        changes: Records describing changed labels and why they changed.

    Mixed-label images are promoted to metatext only if all scene-text boxes
    are close to existing metatext. After classification, every metatext box
    must be fully inside the top or bottom edge region. Otherwise, the entire
    image is classified as scene text, including originally metatext boxes.
    """
    if width < 1 or height < 1:
        raise ValueError("image dimensions must be positive")
    if not 0 <= horizontal_gap_fraction < 1:
        raise ValueError("horizontal_gap_fraction must be in [0, 1)")
    if not 0 <= vertical_gap_fraction < 1:
        raise ValueError("vertical_gap_fraction must be in [0, 1)")
    if not 0 < metatext_edge_fraction < 0.5:
        raise ValueError("metatext_edge_fraction must be in (0, 0.5)")

    original_meta = {
        index for index, detection in enumerate(detections)
        if detection.get("is_metatext", False)
    }
    original_scene = set(range(len(detections))) - original_meta

    # Step 1: Apply the existing image-level proximity rule.
    if original_meta and original_scene:
        promote_all = all(
            any(
                horizontal <= horizontal_gap_fraction * width
                and vertical <= vertical_gap_fraction * height
                for meta_index in original_meta
                for horizontal, vertical in [
                    _box_gap(
                        detections[meta_index]["xyxy"],
                        detections[scene_index]["xyxy"],
                    )
                ]
            )
            for scene_index in original_scene
        )
    else:
        promote_all = bool(original_meta)

    # Step 2: Require full vertical containment for every metatext box.
    edge_limit = metatext_edge_fraction * height
    bottom_limit = (1 - metatext_edge_fraction) * height
    invalid_metatext = promote_all and any(
        not (
            (0 <= detection["xyxy"][1]
             and detection["xyxy"][3] <= edge_limit)
            or (detection["xyxy"][1] >= bottom_limit
                and detection["xyxy"][3] <= height)
        )
        for detection in detections
    )
    final_meta = promote_all and not invalid_metatext

    # Step 3: Record the final image-level decision without changing input.
    refined = []
    changes = []
    for index, source_detection in enumerate(detections):
        detection = dict(source_detection)
        previous = index in original_meta
        detection["is_metatext"] = final_meta
        detection["region_type"] = "metatext" if final_meta else "scene_text"
        refined.append(detection)
        if previous != final_meta:
            if invalid_metatext:
                reason = "metatext_box_outside_top_bottom_30_percent"
            elif final_meta:
                reason = "image_level_nearby_mixed_text"
            else:
                reason = "image_level_distant_mixed_text"
            changes.append({
                "index": index,
                "xyxy": list(detection["xyxy"]),
                "from": "metatext" if previous else "scene_text",
                "to": detection["region_type"],
                "reason": reason,
            })

    return refined, changes


def plan_metatext_crop(
    width,
    height,
    detections,
    margin_fraction=0.03,
    edge_fraction=0.15,
    horizontal_gap_fraction=0.12,
    vertical_gap_fraction=0.06,
):
    """
    Input:
        width: Original image width.
        height: Original image height.
        detections: OCR dictionaries with xyxy and is_metatext labels.
        margin_fraction: Additional vertical crop margin relative to height.
        edge_fraction: Edge threshold for groups of metatext boxes.
        horizontal_gap_fraction: Horizontal proximity threshold for grouping.
        vertical_gap_fraction: Vertical proximity threshold for grouping.
    Output:
        crop: Crop coordinates and any metatext regions left uncropped.

    An overlay group is cropped in full when any group member is anchored to
    the top or bottom edge. This prevents undetected gaps between OCR lines
    from leaving the upper part of a recognized overlay in the image.
    """
    if width < 1 or height < 1:
        raise ValueError("image dimensions must be positive")
    if not 0 <= margin_fraction < 1 or not 0 < edge_fraction < 0.5:
        raise ValueError("invalid crop margin or edge fraction")
    if not 0 <= horizontal_gap_fraction < 1:
        raise ValueError("horizontal_gap_fraction must be in [0, 1)")
    if not 0 <= vertical_gap_fraction < 1:
        raise ValueError("vertical_gap_fraction must be in [0, 1)")

    metatext = [
        detection for detection in detections
        if detection.get("is_metatext", False)
    ]
    extra = math.ceil(height * margin_fraction)
    top_end = 0
    bottom_start = height
    remaining = []

    for component in _nearby_components(
        metatext,
        width,
        height,
        horizontal_gap_fraction,
        vertical_gap_fraction,
    ):
        group = [metatext[index] for index in component]
        minimum_top = min(detection["xyxy"][1] for detection in group)
        maximum_bottom = max(detection["xyxy"][3] for detection in group)
        touches_top = any(
            detection["xyxy"][1] <= edge_fraction * height
            for detection in group
        )
        touches_bottom = any(
            detection["xyxy"][3] >= (1 - edge_fraction) * height
            for detection in group
        )

        if touches_top:
            top_end = max(
                top_end,
                min(height, math.ceil(maximum_bottom) + extra),
            )
        if touches_bottom:
            bottom_start = min(
                bottom_start,
                max(0, math.floor(minimum_top) - extra),
            )
        if not touches_top and not touches_bottom:
            remaining.extend(group)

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
                           random_attempts=100, refine_labels=True,
                           horizontal_gap_fraction=0.12,
                           vertical_gap_fraction=0.06,
                           generate_random=True):
    """
    Input:
        image: RGB NumPy image (height, width, 3).
        detections: OCR detections with metatext labels and boxes.
        seed: Image-specific random seed for reproducible controls.
        mask_padding: Padding in pixels for scene-text masks.
        crop_margin: Additional crop fraction around edge overlays.
        edge_fraction: Edge-proximity threshold for metatext cropping.
        random_attempts: Attempts to relocate each random mask region.
        refine_labels: Whether to refine mixed OCR labels before masking.
        horizontal_gap_fraction: Horizontal proximity threshold.
        vertical_gap_fraction: Vertical proximity threshold.
        generate_random: Whether to generate random-mask control images.
    Output:
        result: Image variants, crop bounds, and mask statistics.
    """
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be RGB (height, width, 3)")
    height, width = image.shape[:2]
    if refine_labels:
        classified, changes = refine_metatext_labels(
            detections, width, height,
            horizontal_gap_fraction=horizontal_gap_fraction,
            vertical_gap_fraction=vertical_gap_fraction,
        )
    else:
        classified = [dict(detection) for detection in detections]
        changes = []
    crop = plan_metatext_crop(
        width,
        height,
        classified,
        margin_fraction=crop_margin,
        edge_fraction=edge_fraction,
        horizontal_gap_fraction=horizontal_gap_fraction,
        vertical_gap_fraction=vertical_gap_fraction,
    )
    x0, y0, x1, y1 = crop["crop_xyxy"]
    cropped = image[y0:y1, x0:x1].copy()
    # Mask scene text and any metatext that cannot safely be edge-cropped.
    to_mask = [
        detection for detection in classified
        if not detection.get("is_metatext", False)
        or detection in crop["remaining_metatext"]
    ]
    boxes = project_detections_to_crop(to_mask, crop["crop_xyxy"])
    text_mask = boxes_to_mask(
        cropped.shape[1], cropped.shape[0],
        boxes,
        padding=mask_padding,
    )
    random_mask = None
    random_boxes = []
    if generate_random:
        rectangles = _padded_rectangles(
            cropped.shape[1], cropped.shape[0], boxes, mask_padding
        )
        random_mask, random_boxes = random_rectangular_mask(
            cropped.shape[1], cropped.shape[0], rectangles,
            seed=seed, attempts=random_attempts,
        )
    return {
        "original": image.copy(),
        "refined_detections": classified,
        "label_changes": changes,
        "cropped": cropped,
        "text_removed": apply_blackout(cropped, text_mask),
        "random_masked": (
            apply_blackout(cropped, random_mask)
            if random_mask is not None else None
        ),
        "crop_xyxy": crop["crop_xyxy"],
        "mask_xyxy": [box["xyxy"] for box in boxes],
        "top_pixels": crop["top_pixels"],
        "bottom_pixels": crop["bottom_pixels"],
        "text_mask_pixels": int(text_mask.sum()),
        "random_mask_pixels": (
            int(random_mask.sum()) if random_mask is not None else None
        ),
        "random_mask_complete": (
            bool(random_mask.sum() == text_mask.sum())
            if random_mask is not None else None
        ),
        "random_mask_boxes_xyxy": random_boxes,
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
