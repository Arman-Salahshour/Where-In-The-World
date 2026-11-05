"""A3: choose the fixed explainability subset from the test embeddings.

Rerun whenever the country head is retrained. Uses the first C.N_TEST_SMALL test images:

    python scripts/select_explain_ids.py
"""

import argparse
from pathlib import Path

import g07.constants as C
from g07.data.embeddings import load_embedding_set
from g07.explain import (
    EXPLAIN_IDS_PATH,
    HEAD_PATH,
    get_country_predictor_head,
    save_explain_ids,
    select_explain,
    test_predictions,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=900, help="subset size, half correct/half wrong")
    parser.add_argument("--seed", type=int, default=C.SEED)
    parser.add_argument("--head", type=Path, default=HEAD_PATH)
    parser.add_argument("--out", type=Path, default=EXPLAIN_IDS_PATH)
    args = parser.parse_args()

    test = load_embedding_set(0, n_val=0).select("test")
    head, countries = get_country_predictor_head(args.head)

    df = test_predictions(head, test, countries)
    sub = select_explain(df, countries, n=args.n, seed=args.seed)
    save_explain_ids(sub, args.out)

    print(f"test: {len(df)} images, accuracy {df.correct.mean():.3f}")
    print(f"subset: {len(sub)} images, {sub.correct.sum()} correct -> {args.out}")
    if len(sub) < args.n:
        print(f"warning: only {len(sub)} usable test images, asked for {args.n}")
    print(sub.country.value_counts().head().to_string())


if __name__ == "__main__":
    main()
