"""A3: choose the fixed explainability subset from the test embeddings.

Rerun whenever the explained model is retrained. Uses the first C.N_TEST_SMALL test images:

    python scripts/select_explain_ids.py                  # country head: correct = right country
    python scripts/select_explain_ids.py --model flow     # flow: correct = error < CORRECT_KM
"""

import argparse
from pathlib import Path

import g07.constants as C
from g07.data.embeddings import load_embedding_set
from g07.explain import (
    CORRECT_KM,
    EXPLAIN_IDS_PATH,
    FLOW_DIR,
    FLOW_IDS_PATH,
    HEAD_PATH,
    flow_predictions,
    get_country_predictor_head,
    load_flow,
    save_explain_ids,
    select_explain,
    test_predictions,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=("country", "flow"), default="country")
    parser.add_argument("--n", type=int, default=900, help="subset size, half correct/half wrong")
    parser.add_argument("--seed", type=int, default=C.SEED)
    parser.add_argument("--head", type=Path, default=HEAD_PATH)
    parser.add_argument("--flow-dir", type=Path, default=FLOW_DIR)
    parser.add_argument("--correct-km", type=float, default=CORRECT_KM)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    test = load_embedding_set(0, n_val=0).select("test")
    if args.model == "flow":
        flow, _ = load_flow(args.flow_dir)
        df = flow_predictions(flow, test, seed=args.seed, correct_km=args.correct_km)
        # no classes: every country can be in the subset
        countries = df.country.unique()
        out = args.out or FLOW_IDS_PATH
        print(f"test: {len(df)} images, median error {df.error_km.median():.0f} km")
    else:
        head, countries = get_country_predictor_head(args.head)
        df = test_predictions(head, test, countries)
        out = args.out or EXPLAIN_IDS_PATH
        print(f"test: {len(df)} images, accuracy {df.correct.mean():.3f}")

    sub = select_explain(df, countries, n=args.n, seed=args.seed)
    save_explain_ids(sub, out)

    print(f"correct: {df.correct.mean():.3f} of the test images")
    print(f"subset: {len(sub)} images, {sub.correct.sum()} correct -> {out}")
    if len(sub) < args.n:
        print(f"warning: only {len(sub)} usable test images, asked for {args.n}")
    print(sub.country.value_counts().head().to_string())


if __name__ == "__main__":
    main()
