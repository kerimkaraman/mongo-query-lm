"""Hold out part of the queries so models can be tested on text they never saw."""

import random

from mongo_query_lm.generator import OUTPUT_PATH
from mongo_query_lm.tokenizer import load_filter_texts

VALIDATION_FRACTION = 0.1
SPLIT_SEED = 2024


def split_texts(
    texts: list[str], validation_fraction: float, seed: int
) -> tuple[list[str], list[str]]:
    """Split by distinct query, so every copy of a query lands on the same side."""
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1.")
    distinct_texts = sorted(set(texts))
    random.Random(seed).shuffle(distinct_texts)
    held_out_count = round(len(distinct_texts) * validation_fraction)
    held_out = set(distinct_texts[:held_out_count])
    train_texts = [text for text in texts if text not in held_out]
    validation_texts = [text for text in texts if text in held_out]
    return train_texts, validation_texts


def load_split_texts() -> tuple[list[str], list[str]]:
    texts = load_filter_texts(OUTPUT_PATH)
    return split_texts(texts, VALIDATION_FRACTION, SPLIT_SEED)
