"""MLP language model: predict the next character from the previous few."""

import time

import torch
import torch.nn.functional as F
from torch import nn

from mongo_query_lm.bigram import (
    GENERATED_QUERY_COUNT,
    MAX_GENERATED_LENGTH,
    SAMPLING_SEED,
    build_token_stream,
    convert_counts_to_probabilities,
    count_bigrams,
    generate_queries,
)
from mongo_query_lm.generator import OUTPUT_PATH
from mongo_query_lm.loss import compute_average_loss
from mongo_query_lm.metrics import compute_valid_json_rate, is_valid_json_object
from mongo_query_lm.tokenizer import END_TOKEN, CharTokenizer, load_filter_texts

CONTEXT_LENGTH = 8
EMBEDDING_SIZE = 16
HIDDEN_SIZE = 128
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
TRAINING_STEPS = 10_000
LOG_EVERY_STEPS = 1_000
MODEL_SEED = 42
BATCH_SEED = 7
SHOWN_SAMPLE_COUNT = 10
# Positions inside the first query where the context window is already full.
SHOWN_EXAMPLE_START = 8
SHOWN_EXAMPLE_COUNT = 5


class MLPLanguageModel(nn.Module):
    """Embedding -> hidden layer -> a score for every possible next character."""

    def __init__(self, vocabulary_size: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size, EMBEDDING_SIZE)
        self.hidden = nn.Linear(CONTEXT_LENGTH * EMBEDDING_SIZE, HIDDEN_SIZE)
        self.output = nn.Linear(HIDDEN_SIZE, vocabulary_size)

    def forward(self, contexts: torch.Tensor) -> torch.Tensor:
        # B: batch size, T: context length, C: embedding size, H: hidden size.
        embedded = self.embedding(contexts)  # [B, T] -> [B, T, C]
        flattened = embedded.view(len(contexts), -1)  # -> [B, T * C]
        hidden = torch.tanh(self.hidden(flattened))  # -> [B, H]
        return self.output(hidden)  # -> [B, vocabulary] logits


def build_context_examples(
    texts: list[str], tokenizer: CharTokenizer
) -> tuple[torch.Tensor, torch.Tensor]:
    """Every position of every query: the previous CONTEXT_LENGTH ids and the next id."""
    end_id = tokenizer.encode(END_TOKEN)[0]
    contexts, targets = [], []
    for text in texts:
        # Each query starts from a window of end tokens, so it never sees the previous one.
        window = [end_id] * CONTEXT_LENGTH
        for next_id in tokenizer.encode(text + END_TOKEN):
            contexts.append(window)
            targets.append(next_id)
            window = [*window[1:], next_id]
    return torch.tensor(contexts), torch.tensor(targets)


def compute_full_loss(
    model: MLPLanguageModel, contexts: torch.Tensor, targets: torch.Tensor
) -> float:
    with torch.no_grad():
        return F.cross_entropy(model(contexts), targets).item()


def train(
    model: MLPLanguageModel, contexts: torch.Tensor, targets: torch.Tensor
) -> None:
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    batch_generator = torch.Generator().manual_seed(BATCH_SEED)
    print("  step   batch loss   full-data loss")
    for step in range(TRAINING_STEPS + 1):
        # Mini-batch: a random handful of examples per step instead of all of them.
        batch = torch.randint(0, len(targets), (BATCH_SIZE,), generator=batch_generator)
        loss = F.cross_entropy(model(contexts[batch]), targets[batch])
        if step % LOG_EVERY_STEPS == 0:
            full_loss = compute_full_loss(model, contexts, targets)
            print(f"  {step:>5}   {loss.item():>10.4f}   {full_loss:>14.4f}")
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def sample_query(
    model: MLPLanguageModel, tokenizer: CharTokenizer, generator: torch.Generator
) -> str:
    end_id = tokenizer.encode(END_TOKEN)[0]
    window = [end_id] * CONTEXT_LENGTH
    generated_ids: list[int] = []
    while len(generated_ids) < MAX_GENERATED_LENGTH:
        probabilities = F.softmax(model(torch.tensor([window])), dim=1)
        next_id = torch.multinomial(probabilities[0], 1, generator=generator).item()
        if next_id == end_id:
            break
        generated_ids.append(next_id)
        window = [*window[1:], next_id]
    return tokenizer.decode(generated_ids)


def generate_mlp_queries(
    model: MLPLanguageModel, tokenizer: CharTokenizer, count: int, seed: int
) -> list[str]:
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        return [sample_query(model, tokenizer, generator) for _ in range(count)]


def print_shapes(model: MLPLanguageModel, contexts: torch.Tensor) -> None:
    batch = contexts[:BATCH_SIZE]
    with torch.no_grad():
        embedded = model.embedding(batch)
        flattened = embedded.view(len(batch), -1)
        hidden = torch.tanh(model.hidden(flattened))
        logits = model.output(hidden)
    print("Shapes for one mini-batch:")
    print(f"  contexts  {list(batch.shape)}  ({CONTEXT_LENGTH} previous character ids)")
    print(f"  embedded  {list(embedded.shape)}  (each id -> {EMBEDDING_SIZE} numbers)")
    print(
        f"  flattened {list(flattened.shape)}  (the {CONTEXT_LENGTH} vectors side by side)"
    )
    print(f"  hidden    {list(hidden.shape)}  ({HIDDEN_SIZE} neurons)")
    print(f"  logits    {list(logits.shape)}  (a score for every next character)")


def print_parameter_counts(model: MLPLanguageModel) -> None:
    print("\nParameters (numbers the model learns):")
    for name, parameter in model.named_parameters():
        print(f"  {name:<16} {list(parameter.shape)!s:<12} {parameter.numel():>6}")
    total = sum(parameter.numel() for parameter in model.parameters())
    vocabulary_size = model.embedding.num_embeddings
    print(f"  total {total} (the bigram had {vocabulary_size}² = {vocabulary_size**2})")


def print_example_context(
    contexts: torch.Tensor, targets: torch.Tensor, tokenizer: CharTokenizer
) -> None:
    print("\nTraining examples (context -> next character):")
    shown_range = range(SHOWN_EXAMPLE_START, SHOWN_EXAMPLE_START + SHOWN_EXAMPLE_COUNT)
    for index in shown_range:
        context_text = tokenizer.decode(contexts[index].tolist())
        print(f"  {context_text!r:<14} -> {tokenizer.characters[targets[index]]!r}")


def measure_bigram(texts: list[str], tokenizer: CharTokenizer) -> tuple[float, float]:
    token_ids = build_token_stream(texts, tokenizer)
    table = convert_counts_to_probabilities(
        count_bigrams(token_ids, tokenizer.vocabulary_size)
    )
    generated = generate_queries(table, tokenizer, GENERATED_QUERY_COUNT, SAMPLING_SEED)
    return compute_average_loss(token_ids, table), compute_valid_json_rate(generated)


def print_samples(generated: list[str]) -> None:
    print(f"\nFirst {SHOWN_SAMPLE_COUNT} generated queries:")
    for text in generated[:SHOWN_SAMPLE_COUNT]:
        mark = "ok " if is_valid_json_object(text) else "bad"
        print(f"  [{mark}] {text}")


def main() -> None:
    texts = load_filter_texts(OUTPUT_PATH)
    tokenizer = CharTokenizer(texts)
    contexts, targets = build_context_examples(texts, tokenizer)
    torch.manual_seed(MODEL_SEED)
    model = MLPLanguageModel(tokenizer.vocabulary_size)
    print_example_context(contexts, targets, tokenizer)
    print_shapes(model, contexts)
    print_parameter_counts(model)

    print(
        f"\nTraining ({TRAINING_STEPS} steps, batch {BATCH_SIZE}, Adam {LEARNING_RATE}):"
    )
    start = time.perf_counter()
    train(model, contexts, targets)
    print(f"  took {time.perf_counter() - start:.1f} s")

    start = time.perf_counter()
    generated = generate_mlp_queries(
        model, tokenizer, GENERATED_QUERY_COUNT, SAMPLING_SEED
    )
    print(
        f"\nGenerated {len(generated)} queries in {time.perf_counter() - start:.1f} s"
    )
    print_samples(generated)
    bigram_loss, bigram_valid_rate = measure_bigram(texts, tokenizer)
    print("\n                 loss    valid JSON")
    print(f"  bigram        {bigram_loss:.3f}    {bigram_valid_rate:>6.1%}")
    mlp_loss = compute_full_loss(model, contexts, targets)
    print(
        f"  MLP           {mlp_loss:.3f}    {compute_valid_json_rate(generated):>6.1%}"
    )


if __name__ == "__main__":
    main()
