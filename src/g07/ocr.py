"""OCR text detection using the shared J1 bounding-box interface."""

import numpy as np

from g07.interfaces import Box, ImageBoxes, clip_box


def detect_text(image, reader, image_id, min_confidence=0.3):
    """
    Input:
        image: RGB image as a NumPy array with shape (height, width, 3)
        reader: initialized EasyOCR reader
        image_id: identifier from the A1 dataset
        min_confidence: minimum OCR confidence to retain
    Output:
        image_boxes: J1 ImageBoxes containing accepted text detections
    """
    height, width = image.shape[:2]
    boxes = []

    for polygon, _, confidence in reader.readtext(image, detail=1):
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

    return ImageBoxes(image_id=str(image_id), width=width, height=height, boxes=boxes)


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
