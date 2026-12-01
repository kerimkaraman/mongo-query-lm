import pytest

from mongo_query_lm.split import split_texts

TEST_SEED = 5
VALIDATION_FRACTION = 0.25
TEXTS = ["a", "b", "c", "d", "e", "f", "g", "h", "a", "a", "b"]


def test_no_query_lands_on_both_sides() -> None:
    train_texts, validation_texts = split_texts(TEXTS, VALIDATION_FRACTION, TEST_SEED)
    assert not set(train_texts) & set(validation_texts)


def test_every_query_is_kept() -> None:
    train_texts, validation_texts = split_texts(TEXTS, VALIDATION_FRACTION, TEST_SEED)
    assert sorted(train_texts + validation_texts) == sorted(TEXTS)


def test_fraction_applies_to_distinct_queries() -> None:
    _, validation_texts = split_texts(TEXTS, VALIDATION_FRACTION, TEST_SEED)
    distinct_count = len(set(TEXTS))
    assert len(set(validation_texts)) == round(distinct_count * VALIDATION_FRACTION)


def test_same_seed_gives_same_split() -> None:
    assert split_texts(TEXTS, VALIDATION_FRACTION, TEST_SEED) == split_texts(
        TEXTS, VALIDATION_FRACTION, TEST_SEED
    )


@pytest.mark.parametrize("fraction", [0.0, 1.0, -0.1])
def test_fraction_outside_zero_and_one_is_rejected(fraction: float) -> None:
    with pytest.raises(ValueError):
        split_texts(TEXTS, fraction, TEST_SEED)
