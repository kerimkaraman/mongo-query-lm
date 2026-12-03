"""Transformer language model, built up one piece at a time to measure each piece."""

import math
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from mongo_query_lm.attention import (
    BATCH_SEED,
    CONTEXT_LENGTH,
    FOCUS_MARKER,
    Sequences,
    build_query_sequences,
    compute_query_loss,
    generate_attention_queries,
    sample_windows,
)
from mongo_query_lm.bigram import (
    GENERATED_QUERY_COUNT,
    SAMPLING_SEED,
    build_token_stream,
)
from mongo_query_lm.metrics import compute_valid_json_rate
from mongo_query_lm.mlp import print_samples
from mongo_query_lm.split import load_split_texts
from mongo_query_lm.tokenizer import END_TOKEN, CharTokenizer

EMBEDDING_SIZE = 64
FEED_FORWARD_EXPANSION = 4
LEARNING_RATE = 3e-3
TRAINING_STEPS = 5_000
MODEL_SEED = 42
FOCUS_TOP_COUNT = 3
CHECKPOINT_PATH = Path("checkpoints/transformer.pt")
BYTES_PER_KILOBYTE = 1024


@dataclass(frozen=True)
class TransformerSettings:
    """Which transformer pieces are switched on for one variant."""

    name: str
    use_residual: bool
    head_count: int
    use_feed_forward: bool
    use_layer_norm: bool
    block_count: int


# Each variant adds one piece to the one before it.
VARIANTS = (
    TransformerSettings("single head", False, 1, False, False, 1),
    TransformerSettings("+ residual", True, 1, False, False, 1),
    TransformerSettings("+ 4 heads", True, 4, False, False, 1),
    TransformerSettings("+ feed-forward", True, 4, True, False, 1),
    TransformerSettings("+ layer norm", True, 4, True, True, 1),
    TransformerSettings("3 blocks", True, 4, True, True, 3),
)


class AttentionHead(nn.Module):
    """One causal self-attention head, as in step 6."""

    def __init__(self, head_size: int) -> None:
        super().__init__()
        self.head_size = head_size
        self.query = nn.Linear(EMBEDDING_SIZE, head_size, bias=False)
        self.key = nn.Linear(EMBEDDING_SIZE, head_size, bias=False)
        self.value = nn.Linear(EMBEDDING_SIZE, head_size, bias=False)
        causal_mask = torch.tril(
            torch.ones(CONTEXT_LENGTH, CONTEXT_LENGTH, dtype=torch.bool)
        )
        # Not persistent: the mask is fixed, so the checkpoint keeps only learned weights.
        self.register_buffer("causal_mask", causal_mask, persistent=False)

    def compute_attention_weights(self, hidden: torch.Tensor) -> torch.Tensor:
        length = hidden.shape[1]
        scores = self.query(hidden) @ self.key(hidden).transpose(1, 2)
        scores = scores / math.sqrt(self.head_size)
        visible = self.causal_mask[:length, :length]
        return F.softmax(scores.masked_fill(~visible, float("-inf")), dim=-1)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.compute_attention_weights(hidden) @ self.value(hidden)


class MultiHeadAttention(nn.Module):
    """Several heads look in parallel; their outputs are joined and mixed."""

    def __init__(self, head_count: int) -> None:
        super().__init__()
        head_size = EMBEDDING_SIZE // head_count
        self.heads = nn.ModuleList(AttentionHead(head_size) for _ in range(head_count))
        self.projection = nn.Linear(EMBEDDING_SIZE, EMBEDDING_SIZE)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        joined = torch.cat([head(hidden) for head in self.heads], dim=-1)
        return self.projection(joined)


class FeedForward(nn.Module):
    """A small MLP applied to every position on its own: the 'thinking' step."""

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(EMBEDDING_SIZE, FEED_FORWARD_EXPANSION * EMBEDDING_SIZE),
            nn.ReLU(),
            nn.Linear(FEED_FORWARD_EXPANSION * EMBEDDING_SIZE, EMBEDDING_SIZE),
        )

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.layers(hidden)


class TransformerBlock(nn.Module):
    """Attention, then feed-forward, each optionally wrapped in layer norm and a residual."""

    def __init__(self, settings: TransformerSettings) -> None:
        super().__init__()
        self.settings = settings
        self.attention = MultiHeadAttention(settings.head_count)
        self.feed_forward = FeedForward() if settings.use_feed_forward else None
        norm = nn.LayerNorm if settings.use_layer_norm else nn.Identity
        self.attention_norm = norm(EMBEDDING_SIZE)
        self.feed_forward_norm = norm(EMBEDDING_SIZE)

    def apply_sublayer(
        self, hidden: torch.Tensor, sublayer: nn.Module, norm: nn.Module
    ) -> torch.Tensor:
        update = sublayer(norm(hidden))
        # Residual: keep what was there and add the update, instead of replacing it.
        return hidden + update if self.settings.use_residual else update

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        hidden = self.apply_sublayer(hidden, self.attention, self.attention_norm)
        if self.feed_forward is not None:
            hidden = self.apply_sublayer(
                hidden, self.feed_forward, self.feed_forward_norm
            )
        return hidden


class TransformerLanguageModel(nn.Module):
    """Token + position embeddings -> transformer blocks -> next-token scores."""

    def __init__(self, vocabulary_size: int, settings: TransformerSettings) -> None:
        super().__init__()
        self.token_embedding = nn.Embedding(vocabulary_size, EMBEDDING_SIZE)
        self.position_embedding = nn.Embedding(CONTEXT_LENGTH, EMBEDDING_SIZE)
        self.blocks = nn.Sequential(
            *(TransformerBlock(settings) for _ in range(settings.block_count))
        )
        norm = nn.LayerNorm if settings.use_layer_norm else nn.Identity
        self.final_norm = norm(EMBEDDING_SIZE)
        self.output = nn.Linear(EMBEDDING_SIZE, vocabulary_size)

    def embed(self, token_ids: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(token_ids.shape[1])
        return self.token_embedding(token_ids) + self.position_embedding(positions)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        hidden = self.blocks(self.embed(token_ids))  # [B, T] -> [B, T, C]
        return self.output(self.final_norm(hidden))  # -> [B, T, vocabulary] logits


def train(model: TransformerLanguageModel, stream: torch.Tensor) -> None:
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    batch_generator = torch.Generator().manual_seed(BATCH_SEED)
    for _ in range(TRAINING_STEPS):
        inputs, targets = sample_windows(stream, batch_generator)
        loss = F.cross_entropy(model(inputs).flatten(0, 1), targets.flatten())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def run_variant(
    settings: TransformerSettings,
    tokenizer: CharTokenizer,
    stream: torch.Tensor,
    validation_sequences: Sequences,
) -> tuple[TransformerLanguageModel, list[str]]:
    """Train one variant from the same seed, print its row, return the model and samples."""
    torch.manual_seed(MODEL_SEED)
    model = TransformerLanguageModel(tokenizer.vocabulary_size, settings)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    start = time.perf_counter()
    train(model, stream)
    seconds = time.perf_counter() - start
    validation_loss = compute_query_loss(model, validation_sequences)
    generated = generate_attention_queries(
        model, tokenizer, GENERATED_QUERY_COUNT, SAMPLING_SEED
    )
    print(
        f"  {settings.name:<16}{parameter_count:>10}{seconds:>9.0f} s"
        f"{validation_loss:>12.3f}{compute_valid_json_rate(generated):>12.1%}"
    )
    return model, generated


def print_head_focus(
    model: TransformerLanguageModel, tokenizer: CharTokenizer, texts: list[str]
) -> None:
    """Where each head of the first block looks right before an $in list's first value."""
    text = next(text for text in texts if FOCUS_MARKER in text)
    context = END_TOKEN + text[: text.index(FOCUS_MARKER) + len(FOCUS_MARKER)]
    first_block = model.blocks[0]
    with torch.no_grad():
        hidden = first_block.attention_norm(
            model.embed(torch.tensor([tokenizer.encode(context)]))
        )
        print(f"\nHeld-out query: {text}")
        print(f"First block, predicting the character after {context[1:]!r}:")
        for number, head in enumerate(first_block.attention.heads, start=1):
            last_row = head.compute_attention_weights(hidden)[0, -1]
            top = last_row.argsort(descending=True)[:FOCUS_TOP_COUNT].tolist()
            cells = [
                f"{last_row[index]:.0%} {context[max(index - 3, 0) : index + 2]!r}"
                for index in top
            ]
            print(f"  head {number}: " + "   ".join(cells))


def save_checkpoint(model: TransformerLanguageModel) -> None:
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), CHECKPOINT_PATH)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    kilobytes = CHECKPOINT_PATH.stat().st_size / BYTES_PER_KILOBYTE
    print(
        f"\nSaved the last variant to {CHECKPOINT_PATH}: "
        f"{parameter_count} parameters, {kilobytes:.0f} KB"
    )


def load_checkpoint(vocabulary_size: int) -> TransformerLanguageModel:
    """The full transformer (last variant) with the weights saved by main()."""
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"{CHECKPOINT_PATH} not found; run `python -m mongo_query_lm.transformer` first."
        )
    model = TransformerLanguageModel(vocabulary_size, VARIANTS[-1])
    model.load_state_dict(torch.load(CHECKPOINT_PATH, weights_only=True))
    model.eval()
    return model


def main() -> None:
    train_texts, validation_texts = load_split_texts()
    tokenizer = CharTokenizer(train_texts)
    stream = torch.tensor(build_token_stream(train_texts, tokenizer))
    validation_sequences = build_query_sequences(validation_texts, tokenizer)
    print(
        f"Each variant: {TRAINING_STEPS} steps, embedding {EMBEDDING_SIZE}, same seed."
    )
    print(
        f"  {'variant':<16}{'parameters':>10}{'training':>11}{'val loss':>12}{'valid JSON':>12}"
    )
    for settings in VARIANTS:
        model, generated = run_variant(
            settings, tokenizer, stream, validation_sequences
        )
    print_head_focus(model, tokenizer, validation_texts)
    print_samples(generated)
    save_checkpoint(model)


if __name__ == "__main__":
    main()
