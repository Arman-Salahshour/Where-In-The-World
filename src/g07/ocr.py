"""OCR text detection using the shared J1 bounding-box interface."""

import numpy as np

from g07.interfaces import Box, ImageBoxes, clip_box


def detect_text(image, reader, image_id, min_confidence=0.3, return_detections=False):
    """
    Input:
        image: RGB NumPy array with shape (height, width, 3)
        reader: initialized EasyOCR reader
        image_id: unique image identifier
        min_confidence: minimum OCR confidence to retain
        return_detections: return recognized text records alongside ImageBoxes
    Output:
        return_value: ImageBoxes, or (ImageBoxes, OCR records) when requested
    """
    height, width = image.shape[:2]
    boxes = []
    detections = []

    for polygon, text, confidence in reader.readtext(image, detail=1):
        confidence = float(confidence)
        if not np.isfinite(confidence) or not min_confidence <= confidence <= 1.0:
            continue

        points = np.asarray(polygon, dtype=float)
        if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
            continue

        bounds = (
            float(points[:, 0].min()),
            float(points[:, 1].min()),
            float(points[:, 0].max()),
            float(points[:, 1].max()),
        )
        x0, y0, x1, y1 = clip_box(bounds, width, height)
        if x0 >= x1 or y0 >= y1:
            continue

        boxes.append(
            Box(xyxy=(x0, y0, x1, y1), label="text", score=confidence, source="easyocr")
        )
        detections.append({
            "text": str(text),
            "confidence": confidence,
            "xyxy": [x0, y0, x1, y1],
        })

    image_boxes = ImageBoxes(
        image_id=str(image_id), width=width, height=height, boxes=boxes
    )
    if return_detections:
        return image_boxes, detections
    return image_boxes


def detection_fraction(items):
    """
    Input:
        items: sequence of J1 ImageBoxes, including images without detections
    Output:
        fraction: fraction of images with at least one accepted text box
    """
    if not items:
        return 0.0
    return sum(bool(item.boxes) for item in items) / len(items)


# A text box touching both an outer horizontal and vertical margin is
# considered an overlay. Very wide boxes along the top/bottom also qualify.
DEFAULT_VERTICAL_MARGIN = 0.10
DEFAULT_HORIZONTAL_MARGIN = 0.20
DEFAULT_BANNER_WIDTH = 0.75


def classify_ocr(
    detections, image_width, image_height,
    vertical_margin=DEFAULT_VERTICAL_MARGIN,
    horizontal_margin=DEFAULT_HORIZONTAL_MARGIN,
    banner_width=DEFAULT_BANNER_WIDTH,
):
    """
    Input:
        detections: OCR records with text and xyxy bounding boxes
        image_width: width of the image in pixels
        image_height: height of the image in pixels
        vertical_margin: fraction occupied by each top/bottom edge zone
        horizontal_margin: fraction occupied by each left/right edge zone
        banner_width: minimum fraction of image width for edge banners
    Output:
        return_value: image category and metatext flag for each OCR region
    """
    if not detections:
        return "no_text", []

    overlay_flags = []
    for detection in detections:
        x0, y0, x1, y1 = detection["xyxy"]
        touches_vertical_edge = (
            y0 <= vertical_margin * image_height
            or y1 >= (1 - vertical_margin) * image_height
        )
        touches_horizontal_edge = (
            x0 <= horizontal_margin * image_width
            or x1 >= (1 - horizontal_margin) * image_width
        )
        is_wide_banner = (x1 - x0) >= banner_width * image_width
        overlay_flags.append(
            bool(touches_vertical_edge and (
                touches_horizontal_edge or is_wide_banner
            ))
        )

    # Retain mixed images in the scene-text category. Region-level labels
    # and has_metatext remain available for subsequent filtering.
    if all(overlay_flags):
        return "metatext", overlay_flags
    return "text", overlay_flags