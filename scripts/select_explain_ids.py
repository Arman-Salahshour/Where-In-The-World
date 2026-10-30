"""A3: choose the fixed explainability subset from the test embeddings.

Rerun after W1 is retrained on the full embeddings, e.g. the shared 500k ones on Fox:

    python scripts/select_explain_ids.py \
        --embeddings /fp/projects01/ec674/g07_shared/geoclip_500k/geoclip.npz
"""

import argparse
from pathlib import Path

import g07.constants as C
import g07.interfaces as I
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
    parser.add_argument("--embeddings", type=Path, default=C.EMBEDDINGS_PATH)
    parser.add_argument("--head", type=Path, default=HEAD_PATH)
    parser.add_argument("--out", type=Path, default=EXPLAIN_IDS_PATH)
    args = parser.parse_args()

    test = I.EmbeddingSet.load(args.embeddings).select("test")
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
