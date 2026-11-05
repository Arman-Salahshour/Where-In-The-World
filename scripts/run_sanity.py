"""A6: sanity checks on the A5 maps.

python scripts/run_sanity.py                  # mean-map check on all images, class check on 200

Needs output/explain/faithfulness/ from scripts/run_faithfulness.py. GPU needed (class check).
Writes output/explain/sanity/:
    sanity.csv              one row per image and method: mean_map_rho, class_rho
                            (class_rho only for the images of the class check)
    summary.csv             mean with 95% bootstrap CI and median per method
    maps_top2_<method>.npz  maps for the second class (reused when the script is rerun)
    mean_maps.png           mean map of each method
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

import g07.constants as C  # noqa: E402
from g07.data.osv5m import load_splits  # noqa: E402
from g07.explain import (  # noqa: E402
    A5_METHODS,
    EXPLAIN_IDS_PATH,
    FAITHFULNESS_DIR,
    HEAD_PATH,
    METHODS,
    attribute_loader,
    bootstrap_ci,
    class_sensitivity,
    load_classifier,
    load_explain_ids,
    load_maps,
    load_subset_images,
    mean_map_similarity,
    save_maps,
)
from g07.plotting import set_theme  # noqa: E402
from g07.utils import seed_everything  # noqa: E402


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--methods", nargs="+", default=list(A5_METHODS), choices=METHODS)
    parser.add_argument("--n-images", type=int, default=200, help="images in the class check")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--ig-steps", type=int, default=256)
    parser.add_argument("--n-perm", type=int, default=32, help="Shapley orderings per image")
    parser.add_argument("--ids", type=Path, default=EXPLAIN_IDS_PATH)
    parser.add_argument("--head", type=Path, default=HEAD_PATH)
    parser.add_argument("--faith-dir", type=Path, default=FAITHFULNESS_DIR)
    parser.add_argument("--out-dir", type=Path, default=C.OUTPUT_DIR / "explain" / "sanity")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=C.SEED)
    args = parser.parse_args()

    seed_everything(args.seed)
    set_theme()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    # the images and classes of the A5 run, in the same order
    with np.load(args.faith_dir / "classes.npz") as f:
        ids, classes = f["ids"].tolist(), f["classes"]
    sub = load_explain_ids(args.ids).set_index("id").loc[ids].reset_index()

    maps = {m: load_maps(args.faith_dir / f"maps_{m}.npz", ids) for m in args.methods}
    missing = [m for m, v in maps.items() if v is None]
    if missing:
        print(f"no A5 maps for {missing}, skipped")
    maps = {m: v for m, v in maps.items() if v is not None}

    # 1. mean-map similarity on all images
    rows = []
    for method, m in maps.items():
        rho = mean_map_similarity(m)
        rows += [
            {"id": i, "method": method, "mean_map_rho": r} for i, r in zip(ids, rho, strict=True)
        ]
    table = pd.DataFrame(rows)

    # 2. class sensitivity on a seeded part of the images: maps for the second class
    rng = np.random.default_rng(args.seed)
    pos = np.sort(rng.choice(len(ids), size=min(args.n_images, len(ids)), replace=False))
    part_ids = [ids[p] for p in pos]
    model = load_classifier(args.head)
    images = load_subset_images(sub.iloc[pos], load_splits(), args.batch_size, args.num_workers)
    second = torch.as_tensor(classes[pos, 1])

    options = {"ig": {"steps": args.ig_steps}, "shapley": {"n_perm": args.n_perm}}
    class_rows = []
    for method in maps:
        path = out / f"maps_top2_{method}.npz"
        top2 = load_maps(path, part_ids)
        if top2 is None:
            batches = [(x,) for x in images.split(args.batch_size)]
            top2, _, _ = attribute_loader(
                model, batches, method=method, targets=second, **options.get(method, {})
            )
            save_maps(path, part_ids, top2, second.numpy())
        rho = class_sensitivity(maps[method][pos], top2)
        class_rows += [
            {"id": i, "method": method, "class_rho": r} for i, r in zip(part_ids, rho, strict=True)
        ]
        print(f"{method}: class check done")

    table = table.merge(pd.DataFrame(class_rows), on=["id", "method"], how="left")
    table.to_csv(out / "sanity.csv", index=False)

    summary = []
    for method, df in table.groupby("method", sort=False):
        for metric in ("mean_map_rho", "class_rho"):
            values = df[metric].dropna()
            mean, low, high = bootstrap_ci(values)
            summary.append([method, metric, mean, low, high, values.median(), len(values)])
    columns = ["method", "metric", "mean", "ci_low", "ci_high", "median", "n"]
    summary = pd.DataFrame(summary, columns=columns)
    summary.to_csv(out / "summary.csv", index=False)
    print(summary.round(3).to_string(index=False))

    fig = Figure(figsize=(3.2 * len(maps), 3.4))
    axes = np.atleast_1d(fig.subplots(1, len(maps)))
    for ax, (method, m) in zip(axes, maps.items(), strict=True):
        mean = m.mean(axis=0)
        if method in ("ig", "shapley"):
            # signed maps: symmetric range, red supports the class
            vmax = np.abs(mean).max()
            ax.imshow(mean, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        else:
            ax.imshow(mean, cmap="geo_blues")
        ax.set_title(f"{method} mean map", fontsize=9)
        ax.axis("off")
    fig.savefig(out / "mean_maps.png")
    print("->", out)


if __name__ == "__main__":
    main()
