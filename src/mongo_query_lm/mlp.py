"""MLP language model: predict the next character from the previous few."""

import time

import torch
import torch.nn.functional as F
from torch import nn

from mongo_query_lm.bigram import (
    GENERATED_QUERY_COUNT,
    MAX_GENERATED_LENGTH,
    SAMPLING_SEED,
    SMOOTHING_COUNT,
    add_smoothing,
    build_token_stream,
    convert_counts_to_probabilities,
    count_bigrams,
    generate_queries,
)
from mongo_query_lm.loss import compute_average_loss
from mongo_query_lm.metrics import compute_valid_json_rate, is_valid_json_object
from mongo_query_lm.split import load_split_texts
from mongo_query_lm.tokenizer import END_TOKEN, CharTokenizer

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

# Context windows and the next character for each of them.
Examples = tuple[torch.Tensor, torch.Tensor]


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


def compute_full_loss(model: MLPLanguageModel, examples: Examples) -> float:
    contexts, targets = examples
    with torch.no_grad():
        return F.cross_entropy(model(contexts), targets).item()


def train(
    model: MLPLanguageModel, train_examples: Examples, validation_examples: Examples
) -> None:
    contexts, targets = train_examples
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    batch_generator = torch.Generator().manual_seed(BATCH_SEED)
    print("   step   batch loss   train loss   validation loss")
    for step in range(TRAINING_STEPS + 1):
        # Mini-batch: a random handful of examples per step instead of all of them.
        batch = torch.randint(0, len(targets), (BATCH_SIZE,), generator=batch_generator)
        loss = F.cross_entropy(model(contexts[batch]), targets[batch])
        if step % LOG_EVERY_STEPS == 0:
            print(
                f"  {step:>5}   {loss.item():>10.4f}"
                f"   {compute_full_loss(model, train_examples):>10.4f}"
                f"   {compute_full_loss(model, validation_examples):>15.4f}"
            )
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


def measure_bigram(
    train_texts: list[str], validation_texts: list[str], tokenizer: CharTokenizer
) -> tuple[float, float, float]:
    """Train loss, validation loss, and valid JSON rate of the smoothed counting bigram."""
    train_ids = build_token_stream(train_texts, tokenizer)
    counts = count_bigrams(train_ids, tokenizer.vocabulary_size)
    table = convert_counts_to_probabilities(add_smoothing(counts, SMOOTHING_COUNT))
    validation_ids = build_token_stream(validation_texts, tokenizer)
    generated = generate_queries(table, tokenizer, GENERATED_QUERY_COUNT, SAMPLING_SEED)
    return (
        compute_average_loss(train_ids, table),
        compute_average_loss(validation_ids, table),
        compute_valid_json_rate(generated),
    )


def print_samples(generated: list[str]) -> None:
    print(f"\nFirst {SHOWN_SAMPLE_COUNT} generated queries:")
    for text in generated[:SHOWN_SAMPLE_COUNT]:
        mark = "ok " if is_valid_json_object(text) else "bad"
        print(f"  [{mark}] {text}")


def print_memorization(
    generated: list[str], train_texts: list[str], validation_texts: list[str]
) -> None:
    train_set, validation_set = set(train_texts), set(validation_texts)
    valid = [text for text in generated if is_valid_json_object(text)]
    copied = sum(text in train_set for text in valid)
    rediscovered = sum(text in validation_set for text in valid)
    print(f"\nOf {len(generated)} generated queries, {len(valid)} are valid JSON:")
    print(f"  copied from the training queries:     {copied}")
    print(f"  equal to a held-out query never seen: {rediscovered}")
    print(
        f"  new, in neither set:                  {len(valid) - copied - rediscovered}"
    )


def print_comparison(
    model: MLPLanguageModel,
    train_examples: Examples,
    validation_examples: Examples,
    generated: list[str],
    bigram_scores: tuple[float, float, float],
) -> None:
    print("\n                   train loss   validation loss   valid JSON")
    bigram_train, bigram_validation, bigram_valid_rate = bigram_scores
    print(
        f"  bigram (+{SMOOTHING_COUNT})    {bigram_train:>10.3f}"
        f"   {bigram_validation:>15.3f}   {bigram_valid_rate:>10.1%}"
    )
    print(
        f"  MLP             {compute_full_loss(model, train_examples):>10.3f}"
        f"   {compute_full_loss(model, validation_examples):>15.3f}"
        f"   {compute_valid_json_rate(generated):>10.1%}"
    )


def main() -> None:
    train_texts, validation_texts = load_split_texts()
    tokenizer = CharTokenizer(train_texts)
    train_examples = build_context_examples(train_texts, tokenizer)
    validation_examples = build_context_examples(validation_texts, tokenizer)
    torch.manual_seed(MODEL_SEED)
    model = MLPLanguageModel(tokenizer.vocabulary_size)
    print_example_context(*train_examples, tokenizer)
    print_shapes(model, train_examples[0])
    print_parameter_counts(model)

    print(
        f"\nTraining on {len(train_texts)} queries, validating on "
        f"{len(validation_texts)} held-out ones ({TRAINING_STEPS} steps):"
    )
    start = time.perf_counter()
    train(model, train_examples, validation_examples)
    print(f"  took {time.perf_counter() - start:.1f} s")

    generated = generate_mlp_queries(
        model, tokenizer, GENERATED_QUERY_COUNT, SAMPLING_SEED
    )
    print_samples(generated)
    print_memorization(generated, train_texts, validation_texts)
    bigram_scores = measure_bigram(train_texts, validation_texts, tokenizer)
    print_comparison(
        model, train_examples, validation_examples, generated, bigram_scores
    )


if __name__ == "__main__":
    main()
