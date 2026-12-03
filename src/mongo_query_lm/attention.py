"""Self-attention language model: every character can look back at all earlier ones."""

import math
import time

import torch
import torch.nn.functional as F
from torch import nn

from mongo_query_lm.bigram import (
    GENERATED_QUERY_COUNT,
    MAX_GENERATED_LENGTH,
    SAMPLING_SEED,
    build_token_stream,
)
from mongo_query_lm.metrics import compute_valid_json_rate
from mongo_query_lm.mlp import print_memorization, print_samples
from mongo_query_lm.split import load_split_texts
from mongo_query_lm.tokenizer import END_TOKEN, CharTokenizer

CONTEXT_LENGTH = 160
EMBEDDING_SIZE = 32
HEAD_SIZE = 32
BATCH_SIZE = 32
LEARNING_RATE = 3e-3
TRAINING_STEPS = 5_000
LOG_EVERY_STEPS = 500
EVALUATION_CHUNK_SIZE = 256
MODEL_SEED = 42
BATCH_SEED = 7
# cross_entropy skips targets with this value, so padding never counts as a prediction.
PADDING_TARGET = -100
MASK_EXAMPLE = '{"age'
FOCUS_MARKER = '{"$in": ["'
FOCUS_TOP_COUNT = 8

# Inputs and targets of the same shape: [number of sequences, CONTEXT_LENGTH].
Sequences = tuple[torch.Tensor, torch.Tensor]


class SelfAttentionLanguageModel(nn.Module):
    """Token + position embeddings -> one causal self-attention head -> next-token scores."""

    def __init__(self, vocabulary_size: int) -> None:
        super().__init__()
        self.token_embedding = nn.Embedding(vocabulary_size, EMBEDDING_SIZE)
        self.position_embedding = nn.Embedding(CONTEXT_LENGTH, EMBEDDING_SIZE)
        self.query = nn.Linear(EMBEDDING_SIZE, HEAD_SIZE, bias=False)
        self.key = nn.Linear(EMBEDDING_SIZE, HEAD_SIZE, bias=False)
        self.value = nn.Linear(EMBEDDING_SIZE, HEAD_SIZE, bias=False)
        self.output = nn.Linear(HEAD_SIZE, vocabulary_size)
        causal_mask = torch.tril(
            torch.ones(CONTEXT_LENGTH, CONTEXT_LENGTH, dtype=torch.bool)
        )
        self.register_buffer("causal_mask", causal_mask)

    def embed(self, token_ids: torch.Tensor) -> torch.Tensor:
        # B: batch size, T: sequence length, C: embedding size.
        positions = torch.arange(token_ids.shape[1])
        return self.token_embedding(token_ids) + self.position_embedding(positions)

    def compute_attention_weights(self, embedded: torch.Tensor) -> torch.Tensor:
        """How much each position looks at each earlier position: [B, T, T], rows sum to 1."""
        length = embedded.shape[1]
        scores = self.query(embedded) @ self.key(embedded).transpose(1, 2)
        scores = scores / math.sqrt(HEAD_SIZE)
        visible = self.causal_mask[:length, :length]
        return F.softmax(scores.masked_fill(~visible, float("-inf")), dim=-1)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        embedded = self.embed(token_ids)  # [B, T] -> [B, T, C]
        weights = self.compute_attention_weights(embedded)  # -> [B, T, T]
        attended = weights @ self.value(embedded)  # -> [B, T, head size]
        return self.output(attended)  # -> [B, T, vocabulary] logits


def sample_windows(stream: torch.Tensor, generator: torch.Generator) -> Sequences:
    """Random CONTEXT_LENGTH slices of the joined queries; targets are shifted by one."""
    starts = torch.randint(
        0, len(stream) - CONTEXT_LENGTH, (BATCH_SIZE,), generator=generator
    )
    offsets = starts[:, None] + torch.arange(CONTEXT_LENGTH)
    return stream[offsets], stream[offsets + 1]


def build_query_sequences(texts: list[str], tokenizer: CharTokenizer) -> Sequences:
    """One padded row per query, starting from the end token like generation does."""
    end_id = tokenizer.encode(END_TOKEN)[0]
    inputs = torch.full((len(texts), CONTEXT_LENGTH), end_id)
    targets = torch.full((len(texts), CONTEXT_LENGTH), PADDING_TARGET)
    for row, text in enumerate(texts):
        token_ids = tokenizer.encode(END_TOKEN + text + END_TOKEN)
        if len(token_ids) - 1 > CONTEXT_LENGTH:
            raise ValueError(f"Query longer than {CONTEXT_LENGTH} characters: {text}")
        inputs[row, : len(token_ids) - 1] = torch.tensor(token_ids[:-1])
        targets[row, : len(token_ids) - 1] = torch.tensor(token_ids[1:])
    return inputs, targets


def compute_query_loss(
    model: SelfAttentionLanguageModel, sequences: Sequences
) -> float:
    """Average loss per real character, in chunks to keep memory small."""
    inputs, targets = sequences
    total_loss, total_count = 0.0, 0
    with torch.no_grad():
        for start in range(0, len(inputs), EVALUATION_CHUNK_SIZE):
            chunk = slice(start, start + EVALUATION_CHUNK_SIZE)
            logits = model(inputs[chunk])
            total_loss += F.cross_entropy(
                logits.flatten(0, 1), targets[chunk].flatten(), reduction="sum"
            ).item()
            total_count += (targets[chunk] != PADDING_TARGET).sum().item()
    return total_loss / total_count


def train(
    model: SelfAttentionLanguageModel,
    stream: torch.Tensor,
    train_sequences: Sequences,
    validation_sequences: Sequences,
) -> None:
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    batch_generator = torch.Generator().manual_seed(BATCH_SEED)
    print("   step   batch loss   train loss   validation loss")
    for step in range(TRAINING_STEPS + 1):
        inputs, targets = sample_windows(stream, batch_generator)
        loss = F.cross_entropy(model(inputs).flatten(0, 1), targets.flatten())
        if step % LOG_EVERY_STEPS == 0:
            print(
                f"  {step:>5}   {loss.item():>10.4f}"
                f"   {compute_query_loss(model, train_sequences):>10.4f}"
                f"   {compute_query_loss(model, validation_sequences):>15.4f}"
            )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def sample_query(
    model: SelfAttentionLanguageModel,
    tokenizer: CharTokenizer,
    generator: torch.Generator,
) -> str:
    end_id = tokenizer.encode(END_TOKEN)[0]
    token_ids = [end_id]
    while len(token_ids) <= MAX_GENERATED_LENGTH:
        context = torch.tensor([token_ids[-CONTEXT_LENGTH:]])
        probabilities = F.softmax(model(context)[0, -1], dim=0)
        next_id = torch.multinomial(probabilities, 1, generator=generator).item()
        if next_id == end_id:
            break
        token_ids.append(next_id)
    return tokenizer.decode(token_ids[1:])


def generate_attention_queries(
    model: SelfAttentionLanguageModel, tokenizer: CharTokenizer, count: int, seed: int
) -> list[str]:
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        return [sample_query(model, tokenizer, generator) for _ in range(count)]


def print_causal_mask() -> None:
    print(
        f"Causal mask for {MASK_EXAMPLE!r} (row = position predicting, 1 = may look at):"
    )
    characters = list(MASK_EXAMPLE)
    mask = torch.tril(torch.ones(len(characters), len(characters), dtype=torch.int))
    print("        " + "  ".join(f"{character:>3}" for character in characters))
    for character, row in zip(characters, mask.tolist(), strict=True):
        print(f"  {character:>3}   " + "  ".join(f"{value:>3}" for value in row))


def print_shapes(model: SelfAttentionLanguageModel, stream: torch.Tensor) -> None:
    inputs, _ = sample_windows(stream, torch.Generator().manual_seed(BATCH_SEED))
    with torch.no_grad():
        embedded = model.embed(inputs)
        weights = model.compute_attention_weights(embedded)
        logits = model(inputs)
    print("\nShapes for one batch:")
    print(f"  inputs    {list(inputs.shape)}  ({CONTEXT_LENGTH} characters per row)")
    print(f"  embedded  {list(embedded.shape)}  (token + position embedding)")
    print(f"  weights   {list(weights.shape)}  (each position x each position)")
    print(f"  logits    {list(logits.shape)}  (a prediction at every position)")
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(f"  parameters: {parameter_count}")


def print_attention_focus(
    model: SelfAttentionLanguageModel, tokenizer: CharTokenizer, texts: list[str]
) -> None:
    """Where the model looks right before writing the first value of an $in list."""
    text = next(text for text in texts if FOCUS_MARKER in text)
    position = text.index(FOCUS_MARKER) + len(FOCUS_MARKER)
    context = END_TOKEN + text[:position]
    with torch.no_grad():
        embedded = model.embed(torch.tensor([tokenizer.encode(context)]))
        last_row = model.compute_attention_weights(embedded)[0, -1]
    print(f"\nHeld-out query: {text}")
    print(
        f"Predicting the character after {text[:position]!r} (real: {text[position]!r})"
    )
    print(f"Top {FOCUS_TOP_COUNT} positions it looks at:")
    for index in last_row.argsort(descending=True)[:FOCUS_TOP_COUNT].tolist():
        window = context[max(index - 4, 0) : index + 3]
        print(f"  {last_row[index].item():>6.1%}  {context[index]!r} in {window!r}")


def main() -> None:
    train_texts, validation_texts = load_split_texts()
    tokenizer = CharTokenizer(train_texts)
    stream = torch.tensor(build_token_stream(train_texts, tokenizer))
    train_sequences = build_query_sequences(train_texts, tokenizer)
    validation_sequences = build_query_sequences(validation_texts, tokenizer)
    torch.manual_seed(MODEL_SEED)
    model = SelfAttentionLanguageModel(tokenizer.vocabulary_size)
    print_causal_mask()
    print_shapes(model, stream)

    print(
        f"\nTraining on random {CONTEXT_LENGTH}-character windows ({TRAINING_STEPS} steps):"
    )
    start = time.perf_counter()
    train(model, stream, train_sequences, validation_sequences)
    print(f"  took {time.perf_counter() - start:.1f} s")

    print_attention_focus(model, tokenizer, validation_texts)
    generated = generate_attention_queries(
        model, tokenizer, GENERATED_QUERY_COUNT, SAMPLING_SEED
    )
    print_samples(generated)
    print_memorization(generated, train_texts, validation_texts)
    print(f"\nValid JSON rate: {compute_valid_json_rate(generated):.1%}")


if __name__ == "__main__":
    main()
