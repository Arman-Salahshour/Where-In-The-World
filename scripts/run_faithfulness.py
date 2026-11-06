"""A5: attribution maps of every method on the explainability subset, then deletion/insertion.

python scripts/run_faithfulness.py                      # all A5 methods on the whole subset
python scripts/run_faithfulness.py --n-images 64        # dry run: checks the script and timing
python scripts/run_faithfulness.py --methods shapley    # add one method; finished maps are reused
python scripts/run_faithfulness.py --model flow         # the flow model, -> output/explain_flow/

Needs the subset ids (scripts/select_explain_ids.py) and the country head. GPU needed.
Writes output/explain/faithfulness/ (flow: output/explain_flow/faithfulness/):
    maps_<method>.npz       patch maps (N, 16, 16) with ids and targets, reused by A6 and A7
    targets.npz             explained and second target per image, correct (A6, A7 read it)
    classes.npz             country head only: ids and the top-2 classes per image
    faithfulness.csv        one row per image and method, AUCs relative to the full image
    summary.csv             mean and 95% bootstrap CI per method, all / correct / wrong images
    curves.npz, deletion_insertion.png, results.json (J1 result rows)
The evaluation covers every method whose maps exist, so separate jobs can add methods.
"""

import argparse
import os
import time
from pathlib import Path

# a script never shows plots, and a Jupyter kernel may export an inline backend
os.environ["MPLBACKEND"] = "Agg"

import numpy as np  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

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
    attribute_loader,
    evaluate_maps,
    explain_dir,
    load_explain_ids,
    load_explained_model,
    load_maps,
    load_subset_images,
    plot_mean_curves,
    save_maps,
    save_targets,
    summarize,
    to_xyz,
    top_classes,
)
from g07.plotting import set_theme  # noqa: E402
from g07.utils import seed_everything  # noqa: E402


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", choices=("country", "flow"), default="country")
    parser.add_argument("--methods", nargs="+", default=list(A5_METHODS), choices=METHODS)
    parser.add_argument("--n-images", type=int, default=0, help="first n subset images, 0 = all")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--ig-steps", type=int, default=256)
    parser.add_argument("--n-perm", type=int, default=32, help="Shapley orderings per image")
    parser.add_argument("--step", type=int, default=8, help="patches per curve step")
    parser.add_argument("--n-random", type=int, default=3, help="random orderings to average")
    parser.add_argument("--ids", type=Path, default=None, help="default: the model's subset")
    parser.add_argument("--head", type=Path, default=HEAD_PATH)
    parser.add_argument("--flow-dir", type=Path, default=FLOW_DIR)
    parser.add_argument("--ode-steps", type=int, default=ODE_STEPS, help="flow: steps of log p")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=C.SEED)
    args = parser.parse_args()

    seed_everything(args.seed)
    set_theme()
    flow = args.model == "flow"
    out = args.out_dir or explain_dir(args.model) / "faithfulness"
    out.mkdir(parents=True, exist_ok=True)

    sub = load_explain_ids(args.ids or (FLOW_IDS_PATH if flow else EXPLAIN_IDS_PATH))
    if args.n_images:
        sub = sub.iloc[: args.n_images].reset_index(drop=True)
    ids = sub.id.tolist()

    model = load_explained_model(args.model, args.head, args.flow_dir, args.ode_steps)
    images = load_subset_images(sub, load_splits(), args.batch_size, args.num_workers)

    if flow:
        # the predicted location (medoid of the flow samples) and a distant second one (A6)
        targets = to_xyz(sub[["pred_lat", "pred_lon"]].to_numpy())
        second = to_xyz(sub[["alt_lat", "alt_lon"]].to_numpy())
        correct = sub.correct.to_numpy()
        print(f"{len(ids)} images, median error {sub.error_km.median():.0f} km")
    else:
        # every method explains the live prediction of the model, not the stored one from A3
        classes = top_classes(model, images, k=2)
        targets, second = classes[:, 0], classes[:, 1]
        np.savez(out / "classes.npz", ids=np.asarray(ids, dtype=str), classes=classes.numpy())
        live = np.asarray(model.countries)[targets.numpy()]
        correct = live == sub.country.to_numpy()
        agree = (live == sub.pred).mean()
        print(f"{len(ids)} images, live vs stored prediction agree: {agree:.4f}")
    save_targets(out / "targets.npz", ids, targets.numpy(), second.numpy(), correct)

    # 1. maps
    options = {"ig": {"steps": args.ig_steps}, "shapley": {"n_perm": args.n_perm}}
    seconds = {}
    for method in args.methods:
        path = out / f"maps_{method}.npz"
        if load_maps(path, ids) is not None:
            print(f"{method}: maps exist, reused")
            continue
        batches = [(x,) for x in images.split(args.batch_size)]
        start = time.perf_counter()
        maps, _, _ = attribute_loader(
            model, batches, method=method, targets=targets, **options.get(method, {})
        )
        seconds[method] = (time.perf_counter() - start) / len(ids)
        save_maps(path, ids, maps, targets.numpy())
        print(f"{method}: {seconds[method]:.2f} s per image -> {path}")

    # 2. deletion / insertion for every method with maps
    maps = {m: load_maps(out / f"maps_{m}.npz", ids) for m in METHODS}
    maps = {m: v for m, v in maps.items() if v is not None}
    table, curves, fractions = evaluate_maps(
        model, images, maps, targets, step=args.step, n_random=args.n_random
    )
    info = sub[["id", "country"]].assign(correct=correct)
    if not flow:
        info["live"] = live
    table = table.join(info, on="index")
    table.to_csv(out / "faithfulness.csv", index=False)

    summary = summarize(table)
    summary.to_csv(out / "summary.csv", index=False)
    print(summary.round(4).to_string(index=False))

    curve_arrays = {f"{m}_{k}": v for m, c in curves.items() for k, v in c.items()}
    np.savez(out / "curves.npz", fractions=fractions, **curve_arrays)
    fig = Figure(figsize=(11, 4.2))
    if flow:
        ylabel = "log p(target) - log p(target | full image)"
    else:
        ylabel = "p(target) / p(target | full image)"
    plot_mean_curves(curves, fractions, *fig.subplots(1, 2), ylabel=ylabel)
    fig.savefig(out / "deletion_insertion.png")

    name = "A_faithfulness_flow" if flow else "A_faithfulness"
    rows = [
        I.ResultRow(f"{name}_{r.method}", "test_explain", f"{r.metric}_mean", r.mean, n=r.n)
        for r in summary[summary.group == "all"].itertuples()
    ]
    run_info = {"methods": list(maps), "seconds_per_image": seconds, **vars(args)}
    run_info = {k: str(v) if isinstance(v, Path) else v for k, v in run_info.items()}
    I.write_results(rows, out / "results.json", run_info=run_info)
    print("->", out)


if __name__ == "__main__":
    main()
