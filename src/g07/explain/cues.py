"""Where the cues are in an image.

Things (sign, plate, road marking, pole, bollard, car hood): Grounding DINO boxes, saved as J1
ImageBoxes in pixels of the original image, like the OCR text boxes (C).
Stuff (sky, road, vegetation, terrain, building): SegFormer (ADE20K) labels per pixel of the
224 crop the model sees.
cue_regions turns both into boolean masks of the 224 crop, the frame of the attribution maps.
Step-by-step versions: notebooks/04_explain.ipynb (section 4) and 09_cues.ipynb.
"""

from __future__ import annotations

import re

import numpy as np
import torch
from matplotlib.patches import Rectangle
from torch import nn

from g07.interfaces import BOX_LABELS, Box, ImageBoxes, clip_box
from g07.plotting import SERIES
from g07.utils import get_device

DINO_ID = "IDEA-Research/grounding-dino-tiny"

# Lowercase phrases, each ending with a period: DINO scores every box against every phrase.
# Vegetation is left to the segmentation: DINO boxes for it cover most of the image.
CUE_PROMPT = (
    "traffic sign. license plate. road marking. lane line. utility pole. street light. "
    "bollard. car hood."
)

# Prompt phrase -> J1 label. A detection is kept only if its phrase contains a full key, so
# partial phrases such as "road" (from "road marking", often the whole road) are dropped.
# Order matters for merged phrases: "sign pole" -> "sign".
PHRASE_TO_LABEL = {
    "license plate": "license_plate",
    "road marking": "road_marking",
    "lane line": "road_marking",
    "car hood": "car_meta",
    "bollard": "bollard",
    "street light": "pole",
    "sign": "sign",
    "pole": "pole",
    "vegetation": "vegetation",
}

SEG_ID = "nvidia/segformer-b2-finetuned-ade-512-512"
# input size SegFormer was fine-tuned on
SEG_SIZE = (512, 512)

# Stuff label -> ADE20K class names. ADE names can list synonyms ("earth, ground"),
# a class belongs to a stuff label if one of its names is in the list.
STUFF_CLASSES = {
    "sky": ("sky",),
    "road": ("road", "route", "dirt track", "path", "sidewalk", "pavement"),
    "vegetation": ("tree", "grass", "plant", "flora", "palm", "flower", "field"),
    "terrain": ("earth", "ground", "mountain", "mount", "hill", "sand", "rock", "stone", "land"),
    "building": ("building", "edifice", "house", "skyscraper", "wall"),
}
STUFF_LABELS = tuple(STUFF_CLASSES)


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


def grounded_results(outputs, input_ids, tokenizer, width, height, threshold, text_threshold):
    """
    Post-processing of Grounding DINO for one image, done here so it does not depend on the
    transformers version (its own post-processing changed between versions).

    Input:
        outputs: model output for one image; input_ids: (1, L) prompt tokens
        threshold: minimum box score; text_threshold: minimum score of a prompt token
    Output:
        dict with boxes (K, 4) in original pixels, scores (K,), text_labels (K phrases)
    """
    probs = outputs.logits[0].sigmoid()
    scores = probs.max(dim=-1).values
    keep = scores > threshold

    # (cx, cy, w, h) in [0, 1] -> (x0, y0, x1, y1) in pixels
    cx, cy, w, h = outputs.pred_boxes[0][keep].unbind(-1)
    boxes = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=-1)
    boxes = boxes * torch.tensor([width, height, width, height], device=boxes.device)

    # phrase of a box: the prompt tokens it scores above text_threshold
    ids = input_ids[0].tolist()
    phrases = []
    for p in probs[keep]:
        positions = (p > text_threshold).nonzero().flatten().tolist()
        # the first and last tokens are [CLS] and [SEP]
        tokens = [ids[i] for i in positions if 0 < i < len(ids) - 1]
        phrases.append(tokenizer.decode(tokens).strip())
    return {"boxes": boxes.cpu(), "scores": scores[keep].cpu(), "text_labels": phrases}


def results_to_boxes(results, image_id, width, height, dropped=None):
    """
    Input:
        results: from grounded_results, or one entry of
            processor.post_process_grounded_object_detection(...)
        image_id: id of the image
        width, height: original image size in pixels
        dropped: optional list; phrases without a J1 label are appended to it
    Output:
        image_boxes: J1 ImageBoxes, source "grounding_dino"
    """
    # newer transformers versions return the phrases as "text_labels"
    phrases = results["text_labels"] if "text_labels" in results else results["labels"]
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
    results = grounded_results(
        outputs, inputs.input_ids, processor.tokenizer, width, height, threshold, text_threshold
    )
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


# Boxes in the 224 crop


def crop_box(xyxy, width, height, size=224):
    """
    Box in original pixels -> box in the size x size crop the model sees. Same geometry as
    data.osv5m.image_transforms: shorter side resized to `size`, then a center crop.
    Returns None if the box is outside the crop.
    """
    short, long = min(width, height), max(width, height)
    new_long = int(size * long / short)
    new_w, new_h = (size, new_long) if width <= height else (new_long, size)
    left = int(round((new_w - size) / 2.0))
    top = int(round((new_h - size) / 2.0))
    sx, sy = new_w / width, new_h / height

    x0, y0, x1, y1 = xyxy
    box = clip_box((x0 * sx - left, y0 * sy - top, x1 * sx - left, y1 * sy - top), size, size)
    if box[0] >= box[2] or box[1] >= box[3]:
        return None
    return box


def box_masks(image_boxes, size=224):
    """J1 ImageBoxes -> {label: (size, size) bool mask of the crop}, union of that label's boxes."""
    masks = {}
    for b in image_boxes.boxes:
        box = crop_box(b.xyxy, image_boxes.width, image_boxes.height, size)
        if box is None:
            continue
        x0, y0, x1, y1 = box
        m = masks.setdefault(b.label, np.zeros((size, size), dtype=bool))
        m[int(y0) : int(np.ceil(y1)), int(x0) : int(np.ceil(x1))] = True
    return masks


# Stuff segmentation


def load_segmenter(model_id=SEG_ID, device=None):
    """SegFormer processor and model (eval mode). Downloads the weights on first use."""
    from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation

    device = device or get_device()
    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModelForSemanticSegmentation.from_pretrained(model_id).to(device).eval()
    return processor, model


def stuff_lookup(id2label):
    """ADE20K class id -> index into STUFF_LABELS, -1 for every other class."""
    lookup = np.full(len(id2label), -1, dtype=np.int64)
    for i, name in id2label.items():
        names = {n.strip().lower() for n in re.split("[,;]", name)}
        for k, aliases in enumerate(STUFF_CLASSES.values()):
            if names & set(aliases):
                lookup[int(i)] = k
                break
    return lookup


def segment_stuff(images, processor, model, chunk=16):
    """
    Input:
        images: (N, 3, H, W) in [0, 1], the crops the model sees
        processor, model: from load_segmenter
    Output:
        stuff: (N, H, W) int8, index into STUFF_LABELS, -1 = none of them
    """
    device = next(model.parameters()).device
    mean = torch.tensor(processor.image_mean, device=device).view(1, 3, 1, 1)
    std = torch.tensor(processor.image_std, device=device).view(1, 3, 1, 1)
    lookup = torch.as_tensor(stuff_lookup(model.config.id2label), device=device)

    out = []
    with torch.inference_mode():
        for batch in images.split(chunk):
            x = batch.to(device)
            h, w = x.shape[-2:]
            # same preprocessing as the processor: resize, then normalize
            x = nn.functional.interpolate(x, size=SEG_SIZE, mode="bilinear", align_corners=False)
            logits = model(pixel_values=(x - mean) / std).logits
            logits = nn.functional.interpolate(logits, size=(h, w), mode="bilinear")
            out.append(lookup[logits.argmax(dim=1)].to(torch.int8).cpu())
    return torch.cat(out).numpy()


def cue_regions(image_boxes, stuff, size=224):
    """
    Input:
        image_boxes: J1 ImageBoxes of one image (DINO)
        stuff: (size, size) segment_stuff labels of the same image
    Output:
        {label: (size, size) bool mask}, only cues present in the image
    """
    regions = box_masks(image_boxes, size)
    for k, label in enumerate(STUFF_LABELS):
        if (stuff == k).any():
            regions[label] = stuff == k
    return regions
