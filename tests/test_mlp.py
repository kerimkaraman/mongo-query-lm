import torch

from mongo_query_lm.mlp import (
    CONTEXT_LENGTH,
    EMBEDDING_SIZE,
    HIDDEN_SIZE,
    MLPLanguageModel,
    build_context_examples,
)
from mongo_query_lm.tokenizer import END_TOKEN, CharTokenizer

TEXTS = ['{"a": 1}', '{"b": 2}']
TEST_SEED = 0
TEST_BATCH_SIZE = 3


def test_one_example_per_character_plus_end_token() -> None:
    tokenizer = CharTokenizer(TEXTS)
    contexts, targets = build_context_examples(TEXTS, tokenizer)
    expected_count = sum(len(text) + 1 for text in TEXTS)
    assert contexts.shape == (expected_count, CONTEXT_LENGTH)
    assert targets.shape == (expected_count,)


def test_each_query_starts_from_end_tokens() -> None:
    tokenizer = CharTokenizer(TEXTS)
    contexts, targets = build_context_examples(TEXTS, tokenizer)
    second_query_start = len(TEXTS[0]) + 1
    for index in (0, second_query_start):
        assert tokenizer.decode(contexts[index].tolist()) == END_TOKEN * CONTEXT_LENGTH
        assert tokenizer.characters[targets[index]] == "{"


def test_context_slides_by_one_character() -> None:
    tokenizer = CharTokenizer(TEXTS)
    contexts, targets = build_context_examples(TEXTS, tokenizer)
    last_context = tokenizer.decode(contexts[len(TEXTS[0])].tolist())
    assert last_context == TEXTS[0][-CONTEXT_LENGTH:]
    assert tokenizer.characters[targets[len(TEXTS[0])]] == END_TOKEN


def test_model_gives_one_score_per_vocabulary_token() -> None:
    torch.manual_seed(TEST_SEED)
    model = MLPLanguageModel(vocabulary_size=10)
    contexts = torch.zeros((TEST_BATCH_SIZE, CONTEXT_LENGTH), dtype=torch.long)
    assert model(contexts).shape == (TEST_BATCH_SIZE, 10)


def test_parameter_count_matches_layer_sizes() -> None:
    vocabulary_size = 10
    model = MLPLanguageModel(vocabulary_size)
    expected = (
        vocabulary_size * EMBEDDING_SIZE
        + CONTEXT_LENGTH * EMBEDDING_SIZE * HIDDEN_SIZE
        + HIDDEN_SIZE
        + HIDDEN_SIZE * vocabulary_size
        + vocabulary_size
    )
    assert sum(parameter.numel() for parameter in model.parameters()) == expected
