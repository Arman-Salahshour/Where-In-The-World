"""A3: the explainability subset is seeded, balanced and independent of row order."""

import numpy as np
import pandas as pd
import pytest

from g07.explain import load_explain_ids, save_explain_ids, select_explain, subset_rows

COUNTRIES = ["NO", "SE", "FI", "DK"]


def fake_predictions(n=200, p_correct=0.4, seed=0):
    """Fake test_predictions output; country "XX" is unseen by the head, so always wrong."""
    rng = np.random.default_rng(seed)
    country = rng.choice([*COUNTRIES, "XX"], size=n)
    correct = (rng.random(n) < p_correct) & (country != "XX")
    return pd.DataFrame(
        {
            # numeric-string ids, like OSV-5M
            "id": [str(10**15 + i) for i in rng.permutation(n)],
            "country": country,
            "pred": np.where(correct, country, "ZZ"),
            "correct": correct,
        }
    )


def test_same_seed_same_ids():
    df = fake_predictions()
    a = select_explain(df, COUNTRIES, n=60, seed=0)
    assert a.id.equals(select_explain(df, COUNTRIES, n=60, seed=0).id)
    assert not a.id.equals(select_explain(df, COUNTRIES, n=60, seed=1).id)


def test_row_order_does_not_matter():
    df = fake_predictions()
    a = select_explain(df, COUNTRIES, n=60)
    b = select_explain(df.sample(frac=1, random_state=1), COUNTRIES, n=60)
    assert a.id.equals(b.id)


def test_balanced_and_unseen_dropped():
    sub = select_explain(fake_predictions(), COUNTRIES, n=60)
    assert len(sub) == 60
    assert sub.correct.sum() == 30
    assert "XX" not in set(sub.country)


@pytest.mark.parametrize("p_correct", [0.1, 0.9])
def test_short_group_is_filled(p_correct):
    # one group has fewer than n // 2 rows: take all of it, fill from the other
    df = fake_predictions(p_correct=p_correct)
    seen = df[df.country.isin(COUNTRIES)]
    short = min(seen.correct.sum(), (~seen.correct).sum())
    assert short < 30

    sub = select_explain(df, COUNTRIES, n=60)
    assert len(sub) == 60
    assert min(sub.correct.sum(), (~sub.correct).sum()) == short


def test_save_load_roundtrip(tmp_path):
    sub = select_explain(fake_predictions(), COUNTRIES, n=60)
    path = tmp_path / "explain_ids.csv"
    save_explain_ids(sub, path)
    assert load_explain_ids(path).equals(sub)


def test_subset_rows_follow_the_subset_order():
    splits = pd.DataFrame(
        {
            "id": ["a", "b", "c", "d"],
            "split": ["train", "test", "test", "test"],
            "image_path": ["pa", "pb", "pc", "pd"],
        }
    )
    sub = pd.DataFrame({"id": ["d", "b"]})
    assert subset_rows(sub, splits).image_path.tolist() == ["pd", "pb"]
    with pytest.raises(ValueError):
        # "a" is a train image
        subset_rows(pd.DataFrame({"id": ["a"]}), splits)
