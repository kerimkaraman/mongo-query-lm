"""Overfitting experiment: the same MLP trained on far fewer queries."""

import time

import torch

from mongo_query_lm.mlp import (
    MODEL_SEED,
    MLPLanguageModel,
    build_context_examples,
    train,
)
from mongo_query_lm.split import load_split_texts
from mongo_query_lm.tokenizer import CharTokenizer

SMALL_TRAIN_QUERY_COUNT = 200


def main() -> None:
    train_texts, validation_texts = load_split_texts()
    # Vocabulary from the full training set, so every held-out query can be encoded.
    tokenizer = CharTokenizer(train_texts)
    small_train_texts = train_texts[:SMALL_TRAIN_QUERY_COUNT]
    small_examples = build_context_examples(small_train_texts, tokenizer)
    validation_examples = build_context_examples(validation_texts, tokenizer)
    torch.manual_seed(MODEL_SEED)
    model = MLPLanguageModel(tokenizer.vocabulary_size)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(
        f"Same MLP ({parameter_count} parameters) trained on only "
        f"{len(small_train_texts)} queries ({len(small_examples[1])} characters), "
        f"validated on {len(validation_texts)} held-out queries:"
    )
    start = time.perf_counter()
    train(model, small_examples, validation_examples)
    print(f"  took {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
