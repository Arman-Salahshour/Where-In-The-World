"""Visual cue boxes (sign, license plate, road marking, pole, vegetation) with Grounding DINO.

Boxes are J1 ImageBoxes in pixels of the original image, like the OCR text boxes (C).
Step-by-step version: notebooks/04_explain.ipynb, section 4.
"""

from __future__ import annotations

import torch
from matplotlib.patches import Rectangle

from g07.interfaces import BOX_LABELS, Box, ImageBoxes, clip_box
from g07.plotting import SERIES
from g07.utils import get_device

DINO_ID = "IDEA-Research/grounding-dino-tiny"

# Lowercase phrases, each ending with a period: DINO scores every box against every phrase.
CUE_PROMPT = "sign. license plate. road marking. pole. vegetation."

# Prompt phrase -> J1 label. A detection is kept only if its phrase contains a full key, so
# partial phrases such as "road" (from "road marking", often the whole road) are dropped.
# Order matters for merged phrases: "sign pole" -> "sign".
PHRASE_TO_LABEL = {
    "license plate": "license_plate",
    "road marking": "road_marking",
    "sign": "sign",
    "pole": "pole",
    "vegetation": "vegetation",
}


def phrase_to_label(phrase):
    """J1 label of a DINO phrase, or None if it contains no full prompt phrase."""
    for key, label in PHRASE_TO_LABEL.items():
        if key in phrase:
            return label
    return None


def load_dino(model_id=DINO_ID, device=None):
    """Grounding DINO processor and model (eval mode). Downloads the weights on first use."""
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    device = device or get_device()
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(device).eval()
    return processor, model


def results_to_boxes(results, image_id, width, height, dropped=None):
    """
    Input:
        results: one entry of processor.post_process_grounded_object_detection(...)
        image_id: id of the image
        width, height: original image size in pixels
        dropped: optional list; phrases without a J1 label are appended to it
    Output:
        image_boxes: J1 ImageBoxes, source "grounding_dino"
    """
    # newer transformers versions return the phrases as "text_labels"
    phrases = results.get("text_labels", results["labels"])
    boxes = []
    for xyxy, score, phrase in zip(
        results["boxes"].tolist(), results["scores"].tolist(), phrases, strict=True
    ):
        label = phrase_to_label(phrase)
        if label is None:
            if dropped is not None:
                dropped.append(phrase)
            continue
        x0, y0, x1, y1 = clip_box(xyxy, width, height)
        if x0 >= x1 or y0 >= y1:
            continue
        boxes.append(Box((x0, y0, x1, y1), label, float(score), source="grounding_dino"))
    return ImageBoxes(image_id=str(image_id), width=width, height=height, boxes=boxes)


def detect_cues(
    image,
    image_id,
    processor,
    model,
    prompt=CUE_PROMPT,
    threshold=0.35,
    text_threshold=0.25,
    dropped=None,
):
    """
    Input:
        image: original PIL image (not the 224 crop: boxes are in original pixels)
        processor, model: from load_dino
        threshold: minimum box score; text_threshold: minimum score of a word in the label
    Output:
        image_boxes: J1 ImageBoxes of the detected cues
    """
    device = next(model.parameters()).device
    inputs = processor(images=image, text=prompt, return_tensors="pt").to(device)
    with torch.inference_mode():
        outputs = model(**inputs)

    width, height = image.size
    kwargs = {"text_threshold": text_threshold, "target_sizes": [(height, width)]}
    post = processor.post_process_grounded_object_detection
    try:
        results = post(outputs, inputs.input_ids, threshold=threshold, **kwargs)[0]
    except TypeError:  # older transformers versions call it box_threshold
        results = post(outputs, inputs.input_ids, box_threshold=threshold, **kwargs)[0]
    return results_to_boxes(results, image_id, width, height, dropped=dropped)


def draw_boxes(image, image_boxes, ax, title=None):
    """Original image with one colored rectangle per box; the same label has the same color."""
    ax.imshow(image)
    for b in image_boxes.boxes:
        x0, y0, x1, y1 = b.xyxy
        color = SERIES[BOX_LABELS.index(b.label)]
        ax.add_patch(
            Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=color, linewidth=2)
        )
        ax.text(
            x0,
            y0,
            f"{b.label} {b.score:.2f}",
            fontsize=7,
            color="white",
            va="bottom",
            bbox={"facecolor": color, "edgecolor": "none", "pad": 1},
        )
    ax.axis("off")
    ax.set_title(title or f"{image_boxes.image_id}: {len(image_boxes.boxes)} cue boxes", fontsize=8)
