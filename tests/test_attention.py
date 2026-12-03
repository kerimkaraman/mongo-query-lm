import pytest
import torch

from mongo_query_lm.attention import (
    BATCH_SIZE,
    CONTEXT_LENGTH,
    PADDING_TARGET,
    SelfAttentionLanguageModel,
    build_query_sequences,
    sample_windows,
)
from mongo_query_lm.tokenizer import END_TOKEN, CharTokenizer

TEXTS = ['{"a": 1}', '{"b": 22}']
VOCABULARY_SIZE = 10
SEQUENCE_LENGTH = 6
CHANGED_POSITION = 4
TEST_SEED = 0


@pytest.fixture
def model() -> SelfAttentionLanguageModel:
    torch.manual_seed(TEST_SEED)
    return SelfAttentionLanguageModel(VOCABULARY_SIZE)


def test_changing_a_later_token_leaves_earlier_predictions_unchanged(
    model: SelfAttentionLanguageModel,
) -> None:
    original = torch.tensor([[1, 2, 3, 4, 5, 6]])
    changed = original.clone()
    changed[0, CHANGED_POSITION] = 9
    with torch.no_grad():
        before, after = model(original), model(changed)
    assert torch.allclose(before[0, :CHANGED_POSITION], after[0, :CHANGED_POSITION])
    assert not torch.allclose(before[0, CHANGED_POSITION], after[0, CHANGED_POSITION])


def test_attention_weights_sum_to_one_and_ignore_the_future(
    model: SelfAttentionLanguageModel,
) -> None:
    token_ids = torch.randint(0, VOCABULARY_SIZE, (2, SEQUENCE_LENGTH))
    with torch.no_grad():
        weights = model.compute_attention_weights(model.embed(token_ids))
    assert torch.allclose(weights.sum(dim=-1), torch.ones(2, SEQUENCE_LENGTH))
    assert torch.all(weights.triu(diagonal=1) == 0)


def test_window_targets_are_inputs_shifted_by_one() -> None:
    stream = torch.arange(CONTEXT_LENGTH * 3)
    inputs, targets = sample_windows(stream, torch.Generator().manual_seed(TEST_SEED))
    assert inputs.shape == (BATCH_SIZE, CONTEXT_LENGTH)
    assert torch.equal(targets, inputs + 1)


def test_query_sequences_start_from_end_token_and_pad_targets() -> None:
    tokenizer = CharTokenizer(TEXTS)
    inputs, targets = build_query_sequences(TEXTS, tokenizer)
    first_length = len(TEXTS[0]) + 1
    expected_inputs = tokenizer.encode(END_TOKEN + TEXTS[0])
    expected_targets = tokenizer.encode(TEXTS[0] + END_TOKEN)
    assert inputs[0, :first_length].tolist() == expected_inputs
    assert targets[0, :first_length].tolist() == expected_targets
    assert torch.all(targets[0, first_length:] == PADDING_TARGET)


def test_query_longer_than_context_is_rejected() -> None:
    long_text = "{" + "a" * CONTEXT_LENGTH + "}"
    with pytest.raises(ValueError):
        build_query_sequences([long_text], CharTokenizer([long_text]))
