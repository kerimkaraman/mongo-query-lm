# mongo-query-lm

A small language model for MongoDB queries, built step by step to learn how model training works: first a character-level model trained **from scratch** to write queries, then the same model adapted with **fine-tuning and LoRA** to turn questions into queries.

**Status:** Part A done, steps 0-7b (synthetic data generator, character-level tokenizer, counting bigram baseline, loss, neural bigram, MLP with a train/validation split, single-head self-attention, transformer, measurement on a real MongoDB). Part B, question to query, is next. See [docs/roadmap.md](docs/roadmap.md) for the steps and what each one teaches.

## Getting started

Requires [uv](https://docs.astral.sh/uv/) (it installs Python 3.13 by itself).

```bash
uv sync
```

## Generate the dataset

```bash
uv run python -m mongo_query_lm.generator
```

Writes 5,000 synthetic MongoDB `find` filters over an e-commerce schema (`customers`, `orders`, `products`) to `data/queries.jsonl`, one per line, and prints samples and statistics. The output is fully determined by the seed, so the same command always produces the same data.

## Inspect the tokenizer

```bash
uv run python -m mongo_query_lm.tokenizer
```

Builds the character-level vocabulary from the generated data and prints it, one example query encoded into token ids and decoded back, and a round-trip check over the whole dataset.

## Counting bigram baseline

```bash
uv run python -m mongo_query_lm.bigram
```

Counts which character follows which in the generated data, samples 1,000 new queries from those probabilities, and measures their valid JSON rate. Result: 2.8% (the training data is 100%). This is the baseline every later model must beat. See [docs/concepts/bigram.md](docs/concepts/bigram.md) for the idea behind it.

## Loss

```bash
uv run python -m mongo_query_lm.loss
```

Measures how surprised a model is by the real next character (average negative log likelihood over the dataset). Uniform random model: 3.989; counting bigram: 1.626. Also prints the loss of every prediction in one query, where the bigram struggles most, and how add-one smoothing keeps the loss finite on text with character pairs never seen in training.

## Neural bigram

```bash
uv run python -m mongo_query_lm.neural_bigram
```

Learns the same next-character table with a single 54 x 54 weight matrix trained by gradient descent in PyTorch (CPU, about 35 s for both runs). Traces one weight during training, compares plain gradient descent with Adam (final loss 1.671 vs 1.627), and checks that the learned probabilities match the counted ones.

## MLP

```bash
uv run python -m mongo_query_lm.mlp
```

Predicts the next character from the previous 8 with an embedding, one hidden layer, and mini-batch training (about 5 s on CPU). Trained on 90% of the distinct queries and measured on the held-out 10%:

| Model | Train loss | Validation loss | Valid JSON |
|---|---|---|---|
| Counting bigram (+1 smoothing) | 1.635 | 1.642 | 2.6% |
| MLP, 8-character context | 0.410 | 0.409 | 33.0% |

The module also reports how many valid samples are copies of training queries.

```bash
uv run python -m mongo_query_lm.overfitting
```

Trains the same MLP on only 200 queries to make overfitting visible: train loss keeps falling while validation loss turns back up after about 3,000 steps.

## Self-attention

```bash
uv run python -m mongo_query_lm.attention
```

One causal self-attention head over the whole query (up to 160 characters), with token and position embeddings, trained on random 160-character windows (about 20 s on CPU). Prints the causal mask, tensor shapes, and where the model looks before writing a value.

| Model | Looks at | Validation loss | Valid JSON |
|---|---|---|---|
| Counting bigram | last character | 1.642 | 2.6% |
| MLP | last 8 characters | 0.409 | 33.0% |
| Single-head self-attention | whole query | 1.031 | 0.2% |

Seeing the whole query is not enough on its own: the weighted average loses the current character and the order of recent ones. The transformer block in the next step adds the missing pieces.

## Transformer

```bash
uv run python -m mongo_query_lm.transformer
```

Builds the transformer one piece at a time from the same seed and measures each variant (about 9 minutes on CPU for all six):

| Variant | Parameters | Validation loss | Valid JSON |
|---|---|---|---|
| Single head | 33,654 | 0.622 | 16.1% |
| + residual connection | 33,654 | 0.484 | 29.4% |
| + 4 heads | 33,654 | 0.345 | 70.5% |
| + feed-forward layer | 66,742 | 0.306 | 83.4% |
| + layer norm | 67,126 | 0.308 | 81.0% |
| 3 blocks | 166,710 | 0.297 | 96.1% |

For comparison, the 8-character MLP reaches 0.409 and 33.0%. The last variant is saved to `checkpoints/transformer.pt` (678 KB).

## Measuring on MongoDB

Needs Docker. Start a local MongoDB, then run the check (uses the saved transformer, about 1 minute):

```bash
docker run -d --name mongo-query-lm -p 27017:27017 mongo:8.0
uv run python -m mongo_query_lm.mongodb_check
```

Fills the database with 500 synthetic documents per collection, generates 1000 filters, and runs each one. Every column is stricter than the one before it:

| Filters | Valid JSON | Accepted by MongoDB | Fits the schema | Finds documents |
|---|---|---|---|---|
| Training data (reference) | 100% | 100% | 100% | 95.8% |
| Transformer | 96.1% | 96.1% | 82.7% | 77.2% |

"Fits the schema" means the fields exist and belong to one collection, and every value has the right type and an allowed value or range. The most common failure is a repeated field (49 of 1000).

## Development

```bash
uv run pytest
uv run ruff check .
uv run ruff format .
```
