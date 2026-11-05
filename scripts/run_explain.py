"""B1: saliency heatmaps, deletion/insertion curves and Grounding DINO cue boxes for a few images.

python scripts/run_explain.py --n-images 5 --method grad

Needs the splits (see README) and the country head (make baselines). GPU recommended.
Writes output/explain/: figures/, auc.csv, results.json and boxes.json.
"""

import argparse
import os
from functools import partial
from pathlib import Path

# a script never shows plots, and a Jupyter kernel may export an inline backend
os.environ["MPLBACKEND"] = "Agg"

import torch  # noqa: E402

import g07.constants as C  # noqa: E402
from g07.data.osv5m import image_transforms, load_splits, read_image  # noqa: E402
from g07.explain import HEAD_PATH, load_classifier, run_pipeline  # noqa: E402
from g07.explain.cues import detect_cues, load_dino  # noqa: E402
from g07.plotting import set_theme  # noqa: E402
from g07.utils import seed_everything  # noqa: E402


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--n-images", type=int, default=5)
    # only test images are kept as images, train and val are embeddings only
    parser.add_argument("--split", default="test", choices=("test",))
    parser.add_argument("--method", default="grad", choices=("grad", "grad_x_input"))
    parser.add_argument("--n-random", type=int, default=3, help="random orderings to average")
    parser.add_argument("--step", type=int, default=8, help="patches per curve step")
    parser.add_argument("--head", type=Path, default=HEAD_PATH)
    parser.add_argument("--out-dir", type=Path, default=C.OUTPUT_DIR / "explain")
    parser.add_argument("--no-dino", action="store_true", help="skip the cue boxes")
    parser.add_argument("--seed", type=int, default=C.SEED)
    args = parser.parse_args()

    seed_everything(args.seed)
    set_theme()

    # a seeded, fixed set of images: rerun on the same ids when the model changes
    splits = load_splits()
    rows = splits[splits.split == args.split].sample(args.n_images, random_state=args.seed)
    ids = rows["id"].tolist()
    # image_path is a member of a test zip ('images/test/NN.zip::member'), read without extracting
    originals = [read_image(p).convert("RGB") for p in rows["image_path"]]
    images = torch.stack([image_transforms(img) for img in originals])

    model = load_classifier(args.head)

    detect = None
    if not args.no_dino:
        processor, dino = load_dino()
        detect = partial(detect_cues, processor=processor, model=dino)

    table = run_pipeline(
        model,
        images,
        ids,
        args.out_dir,
        split=args.split,
        method=args.method,
        n_random=args.n_random,
        step=args.step,
        detect=detect,
        originals=originals,
        true_countries=rows["country"].fillna("").tolist(),
    )
    print(table.to_string(index=False))
    means = table[["auc_del", "auc_del_random", "auc_ins", "auc_ins_random"]].mean()
    print(means.to_string())
    print("->", args.out_dir)


if __name__ == "__main__":
    main()
