"""A3: choose the fixed explainability subset from the test embeddings.

Rerun after W1 is retrained on the full embeddings:

    python scripts/select_explain_ids.py --n 1000
"""

import argparse
from pathlib import Path

import g07.constants as C
import g07.interfaces as I
from g07.explain import (
    EXPLAIN_IDS_PATH,
    get_country_predictor_head,
    save_explain_ids,
    select_explain,
    test_predictions,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=900, help="subset size, half correct/half wrong")
    parser.add_argument("--seed", type=int, default=C.SEED)
    parser.add_argument("--out", type=Path, default=EXPLAIN_IDS_PATH)
    args = parser.parse_args()

    test = I.EmbeddingSet.load(C.EMBEDDINGS_PATH).select("test")
    head, countries = get_country_predictor_head()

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
