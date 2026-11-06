"""A7: which cues the attributions point at, and which cues the model needs.

python scripts/run_cues.py
python scripts/run_cues.py --model flow      # cue deletion: drop of log p of the target location

Needs output/explain/faithfulness/ from scripts/run_faithfulness.py. GPU needed.
The first run downloads Grounding DINO (~700 MB) and SegFormer (~110 MB): set HF_HOME.
Writes output/explain/cues/ (flow: output/explain_flow/cues/):
    boxes.json              DINO cue boxes per image (J1 ImageBoxes, original pixels)
    stuff.npy               (N, 224, 224) stuff labels of the crops (cues.STUFF_LABELS, -1 = none)
    cue_shares.csv          one row per image, method and cue: area, share, enrichment
    cue_deletion.csv        one row per image and cue: p(target) drop, vs random regions
    shares_summary.csv, deletion_summary.csv, cue_enrichment.png
DINO boxes and stuff labels are cached; delete them to recompute.
"""

import argparse
import os
from pathlib import Path

# a script never shows plots, and a Jupyter kernel may export an inline backend
os.environ["MPLBACKEND"] = "Agg"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from tqdm import tqdm  # noqa: E402

import g07.constants as C  # noqa: E402
import g07.interfaces as I  # noqa: E402
from g07.data.osv5m import load_splits  # noqa: E402
from g07.explain import (  # noqa: E402
    A5_METHODS,
    EXPLAIN_IDS_PATH,
    FLOW_DIR,
    FLOW_IDS_PATH,
    HEAD_PATH,
    METHODS,
    ODE_STEPS,
    cue_deletion,
    cue_shares,
    explain_dir,
    load_explain_ids,
    load_explained_model,
    load_maps,
    load_original,
    load_subset_images,
    load_targets,
    subset_rows,
    summarize_cues,
)
from g07.explain.cues import (  # noqa: E402
    cue_regions,
    detect_cues,
    load_dino,
    load_segmenter,
    segment_stuff,
)
from g07.plotting import SERIES, set_theme  # noqa: E402
from g07.utils import seed_everything  # noqa: E402


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", choices=("country", "flow"), default="country")
    parser.add_argument("--methods", nargs="+", default=list(A5_METHODS), choices=METHODS)
    parser.add_argument("--threshold", type=float, default=0.35, help="DINO box score")
    parser.add_argument("--n-random", type=int, default=3, help="random placements per cue")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--ids", type=Path, default=None, help="default: the model's subset")
    parser.add_argument("--head", type=Path, default=HEAD_PATH)
    parser.add_argument("--flow-dir", type=Path, default=FLOW_DIR)
    parser.add_argument("--ode-steps", type=int, default=ODE_STEPS, help="flow: steps of log p")
    parser.add_argument("--faith-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=C.SEED)
    args = parser.parse_args()

    seed_everything(args.seed)
    set_theme()
    flow = args.model == "flow"
    faith_dir = args.faith_dir or explain_dir(args.model) / "faithfulness"
    out = args.out_dir or explain_dir(args.model) / "cues"
    out.mkdir(parents=True, exist_ok=True)

    # the images, targets and correctness of the A5 run, in the same order
    ids, targets, _, correct = load_targets(faith_dir / "targets.npz")
    ids_path = args.ids or (FLOW_IDS_PATH if flow else EXPLAIN_IDS_PATH)
    sub = load_explain_ids(ids_path).set_index("id").loc[ids].reset_index()
    splits = load_splits()
    images = load_subset_images(sub, splits, args.batch_size, args.num_workers)

    model = load_explained_model(args.model, args.head, args.flow_dir, args.ode_steps)

    # 1. DINO boxes on the original images
    boxes_path = out / "boxes.json"
    boxes = I.load_boxes(boxes_path) if boxes_path.exists() else []
    if [b.image_id for b in boxes] != ids:
        processor, dino = load_dino()
        rows = subset_rows(sub, splits)
        boxes = [
            detect_cues(load_original(row), row["id"], processor, dino, threshold=args.threshold)
            for _, row in tqdm(rows.iterrows(), total=len(rows), desc="DINO")
        ]
        I.save_boxes(boxes, boxes_path)
        del processor, dino

    # 2. stuff labels of the crops
    stuff_path = out / "stuff.npy"
    stuff = np.load(stuff_path) if stuff_path.exists() else None
    if stuff is None or len(stuff) != len(ids):
        stuff = segment_stuff(images, *load_segmenter())
        np.save(stuff_path, stuff)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    regions = [cue_regions(b, s) for b, s in zip(boxes, stuff, strict=True)]

    # 3. cue shares of every method's maps
    maps = {m: load_maps(faith_dir / f"maps_{m}.npz", ids) for m in args.methods}
    maps = {m: v for m, v in maps.items() if v is not None}
    rows = []
    for method, m in maps.items():
        for i in range(len(ids)):
            for r in cue_shares(m[i], regions[i]):
                rows.append({"id": ids[i], "method": method, "correct": correct[i], **r})
    shares = pd.DataFrame(rows)
    shares.to_csv(out / "cue_shares.csv", index=False)
    shares_summary = summarize_cues(shares, "enrichment")
    shares_summary.to_csv(out / "shares_summary.csv")
    print(shares_summary.round(3).to_string())

    # 4. cue deletion: does removing the cue hurt more than removing a random region?
    rows = []
    for i in tqdm(range(len(ids)), desc="cue deletion"):
        for r in cue_deletion(model, images[i], targets[i], regions[i], n_random=args.n_random):
            rows.append({"id": ids[i], "correct": correct[i], **r})
    deletion = pd.DataFrame(rows)
    deletion.to_csv(out / "cue_deletion.csv", index=False)
    deletion_summary = summarize_cues(deletion, "effect", by=("label",))
    deletion_summary.to_csv(out / "deletion_summary.csv")
    print(deletion_summary.round(4).to_string())

    # mean enrichment per cue, one bar per method
    mean = shares.groupby(["label", "method"]).enrichment.mean().unstack("method")
    fig = Figure(figsize=(10, 4))
    ax = fig.subplots()
    width = 0.8 / len(mean.columns)
    x = np.arange(len(mean))
    for k, method in enumerate(mean.columns):
        ax.bar(x + k * width, mean[method], width, label=method, color=SERIES[k])
    ax.axhline(1, color="grey", linewidth=1)
    ax.set_xticks(x + 0.4 - width / 2, mean.index, rotation=30)
    ax.set(ylabel="share of attribution / share of area", title="Cue enrichment")
    ax.legend()
    fig.savefig(out / "cue_enrichment.png")
    print("->", out)


if __name__ == "__main__":
    main()
