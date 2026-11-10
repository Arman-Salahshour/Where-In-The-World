"""A6: sanity checks on the A5 maps.

python scripts/run_sanity.py                  # mean-map check on all images, class check on 200
python scripts/run_sanity.py --model flow     # flow: second target = a distant second location
python scripts/run_sanity.py --model flow --n-images 900 --shard 0 --n-shards 8   # one of 8 jobs
python scripts/run_sanity.py --model flow --n-images 900 --merge --n-shards 8     # combine (CPU)

Needs output/explain/faithfulness/ from scripts/run_faithfulness.py. GPU needed (class check).
Writes output/explain/sanity/ (flow: output/explain_flow/sanity/):
    sanity.csv              one row per image and method: mean_map_rho, class_rho
                            (class_rho only for the images of the class check)
    summary.csv             mean with 95% bootstrap CI and median per method
    maps_top2_<method>.npz  maps for the second class (reused when the script is rerun)
    mean_maps.png           mean map of each method
With --shard, only that part's second-class maps are computed, in <out>/shards/<shard>/;
--merge combines them and writes the files above (same --n-images in both).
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
    FLOW_DIR,
    FLOW_IDS_PATH,
    HEAD_PATH,
    METHODS,
    ODE_STEPS,
    attribute_loader,
    bootstrap_ci,
    class_sensitivity,
    explain_dir,
    load_explain_ids,
    load_explained_model,
    load_maps,
    load_subset_images,
    load_targets,
    mean_map_similarity,
    save_maps,
)
from g07.explain.shards import (  # noqa: E402
    add_shard_args,
    check_shard_args,
    merge_npz,
    prepare_shard_dir,
    shard_positions,
)
from g07.plotting import set_theme  # noqa: E402
from g07.utils import seed_everything  # noqa: E402


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", choices=("country", "flow"), default="country")
    parser.add_argument("--methods", nargs="+", default=list(A5_METHODS), choices=METHODS)
    parser.add_argument("--n-images", type=int, default=200, help="images in the class check")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--ig-steps", type=int, default=256)
    parser.add_argument("--n-perm", type=int, default=32, help="Shapley orderings per image")
    parser.add_argument("--ids", type=Path, default=None, help="default: the model's subset")
    parser.add_argument("--head", type=Path, default=HEAD_PATH)
    parser.add_argument("--flow-dir", type=Path, default=FLOW_DIR)
    parser.add_argument("--ode-steps", type=int, default=ODE_STEPS, help="flow: steps of log p")
    parser.add_argument("--faith-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=C.SEED)
    add_shard_args(parser)
    args = parser.parse_args()
    check_shard_args(parser, args)

    seed_everything(args.seed)
    set_theme()
    flow = args.model == "flow"
    faith_dir = args.faith_dir or explain_dir(args.model) / "faithfulness"
    out = args.out_dir or explain_dir(args.model) / "sanity"
    out.mkdir(parents=True, exist_ok=True)

    # the images and targets of the A5 run, in the same order
    ids, _, second_targets, _ = load_targets(faith_dir / "targets.npz")
    ids_path = args.ids or (FLOW_IDS_PATH if flow else EXPLAIN_IDS_PATH)
    sub = load_explain_ids(ids_path).set_index("id").loc[ids].reset_index()

    maps = {m: load_maps(faith_dir / f"maps_{m}.npz", ids) for m in args.methods}
    missing = [m for m, v in maps.items() if v is None]
    if missing:
        print(f"no A5 maps for {missing}, skipped")
    maps = {m: v for m, v in maps.items() if v is not None}

    # the class check runs on a seeded part of the images: maps for the second class
    # (flow: a distant second location)
    rng = np.random.default_rng(args.seed)
    pos = np.sort(rng.choice(len(ids), size=min(args.n_images, len(ids)), replace=False))
    part_ids = [ids[p] for p in pos]

    if args.merge:
        for method in maps:
            merged = merge_npz(out, f"maps_top2_{method}.npz", part_ids, args.n_shards)
            if merged is None:
                raise FileNotFoundError(f"no shard has second-class maps of {method}")
            save_maps(out / f"maps_top2_{method}.npz", part_ids, merged["maps"], merged["targets"])
    else:
        # this job's images of the part (all of them without --shard)
        if args.shard is not None:
            pos_job = pos[shard_positions(len(pos), args.batch_size, args.shard, args.n_shards)]
            dest = prepare_shard_dir(out, args.shard, [ids[p] for p in pos_job])
        else:
            pos_job, dest = pos, out
        job_ids = [ids[p] for p in pos_job]
        second = second_targets[torch.as_tensor(pos_job)]

        options = {"ig": {"steps": args.ig_steps}, "shapley": {"n_perm": args.n_perm}}
        model = images = None
        for method in maps:
            path = dest / f"maps_top2_{method}.npz"
            if load_maps(path, job_ids) is not None:
                continue
            if model is None:
                model = load_explained_model(args.model, args.head, args.flow_dir, args.ode_steps)
                images = load_subset_images(
                    sub.iloc[pos_job], load_splits(), args.batch_size, args.num_workers
                )
            batches = [(x,) for x in images.split(args.batch_size)]
            top2, _, _ = attribute_loader(
                model, batches, method=method, targets=second, **options.get(method, {})
            )
            save_maps(path, job_ids, top2, second.numpy())
            print(f"{method}: second-class maps -> {path}")
        if args.shard is not None:
            print("->", dest)
            return

    # 1. mean-map similarity on all images
    rows = []
    for method, m in maps.items():
        rho = mean_map_similarity(m)
        rows += [
            {"id": i, "method": method, "mean_map_rho": r} for i, r in zip(ids, rho, strict=True)
        ]
    table = pd.DataFrame(rows)

    # 2. class sensitivity
    class_rows = []
    for method in maps:
        top2 = load_maps(out / f"maps_top2_{method}.npz", part_ids)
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
