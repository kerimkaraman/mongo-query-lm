import itertools

import pytest
import torch

from mongo_query_lm.transformer import (
    EMBEDDING_SIZE,
    VARIANTS,
    MultiHeadAttention,
    TransformerLanguageModel,
    TransformerSettings,
)

VOCABULARY_SIZE = 10
SEQUENCE_LENGTH = 6
CHANGED_POSITION = 4
TEST_SEED = 0
TEST_HEAD_COUNT = 4
FULL_SETTINGS = VARIANTS[-1]


def build_model(settings: TransformerSettings) -> TransformerLanguageModel:
    torch.manual_seed(TEST_SEED)
    return TransformerLanguageModel(VOCABULARY_SIZE, settings)


@pytest.mark.parametrize("settings", VARIANTS, ids=lambda settings: settings.name)
def test_every_variant_predicts_every_position(settings: TransformerSettings) -> None:
    token_ids = torch.randint(0, VOCABULARY_SIZE, (2, SEQUENCE_LENGTH))
    with torch.no_grad():
        logits = build_model(settings)(token_ids)
    assert logits.shape == (2, SEQUENCE_LENGTH, VOCABULARY_SIZE)


def test_stacked_blocks_still_cannot_see_the_future() -> None:
    model = build_model(FULL_SETTINGS)
    original = torch.tensor([[1, 2, 3, 4, 5, 6]])
    changed = original.clone()
    changed[0, CHANGED_POSITION] = 9
    with torch.no_grad():
        before, after = model(original), model(changed)
    assert torch.allclose(before[0, :CHANGED_POSITION], after[0, :CHANGED_POSITION])
    assert not torch.allclose(before[0, CHANGED_POSITION], after[0, CHANGED_POSITION])


def test_heads_split_the_embedding_between_them() -> None:
    attention = MultiHeadAttention(head_count=TEST_HEAD_COUNT)
    assert len(attention.heads) == TEST_HEAD_COUNT
    assert all(
        head.head_size == EMBEDDING_SIZE // TEST_HEAD_COUNT for head in attention.heads
    )
    hidden = torch.zeros(1, SEQUENCE_LENGTH, EMBEDDING_SIZE)
    assert attention(hidden).shape == hidden.shape


def test_each_variant_changes_exactly_one_setting_from_the_previous() -> None:
    switches = ("use_residual", "head_count", "use_feed_forward", "use_layer_norm")
    for previous, current in itertools.pairwise(VARIANTS):
        changed = [
            name
            for name in (*switches, "block_count")
            if getattr(previous, name) != getattr(current, name)
        ]
        assert len(changed) == 1, current.name
