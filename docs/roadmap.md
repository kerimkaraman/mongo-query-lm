# Roadmap

Each step teaches one concept and shows it in real numbers. A step is ticked only after it is understood, approved, and committed.

## Part A: a language model from scratch

- [x] **0. Data generator:** define the e-commerce schema and generate thousands of example queries from code.
  Concepts: synthetic data, variety, reproducibility (seeds).
- [x] **1. Tokenizer:** turn query text into numbers and back.
  Concepts: token, vocabulary, encode/decode.
- [x] **2. Counting bigram:** count which character follows which, then sample new queries.
  Concepts: probability, sampling. First measurement: valid JSON rate.
- [x] **3. Loss:** score how good a model is.
  Concepts: negative log likelihood; random model vs counting model.
- [x] **4. Neural bigram:** learn the same table with a neural network.
  Concepts: tensor, weights, gradient, autograd, gradient descent.
- [x] **5a. MLP:** look at the previous few characters.
  Concepts: context window, embedding, hidden layer, mini-batch, `nn.Module`.
- [x] **5b. Train/validation split:** test the model on queries it never saw.
  Concepts: validation loss, overfitting, smoothing (unseen pairs have zero probability and infinite loss).
- [x] **6. Self-attention:** let a character look back at a far-away one (a `}` at its `{`).
  Concepts: attention, query/key/value, position embedding, causal mask.
- [x] **7a. Transformer block:** add a residual connection, multiple heads, a feed-forward layer, and layer norm one at a time, then stack blocks.
  Concepts: residual connection, multi-head attention, feed-forward layer, layer norm, transformer block.
- [x] **7b. Valid query rate:** run the generated queries on a real MongoDB and check them against the schema.
  Concepts: valid query rate, schema conformance.

## Part B: question → query

Our Part A model already knows how to write queries; Part B teaches it to answer questions. This is the "pretrain, then adapt" process used for large models, done on our own small model.

- [ ] **8. Question-query pairs:** the generator also writes a question for each query.
  Concepts: conditional generation, a question-query dataset.
- [ ] **9. Trained from zero:** a fresh transformer learns question → query from the pairs only (baseline).
- [ ] **10. Fine-tuning our model:** continue training the Part A model on the pairs.
  Concepts: pretraining vs fine-tuning, does knowing queries first help?
- [ ] **11. LoRA on our model:** freeze the Part A weights and train small adapters instead.
  Concepts: frozen weights, adapter, rank, trainable parameter count.
- [ ] **12. Evaluation:** compare steps 9-11 on the same test set, plus a small pretrained model run zero-shot (no training) as a reference.
  Concepts: execution accuracy, a hand-written test set for real generalization.
- [ ] **13. (optional) Publish to Hugging Face:** upload the from-zero, fine-tuned, and LoRA versions with a model card that shows the step 12 results.
  Concepts: model card, sharing weights, adapter size vs full model size.

## What I learned

Filled in after each approved step.

### 0. Data generator
- A model only learns from examples; with no dataset, I generate one from code. Every generated query is valid by construction and matches the schema.
- One seeded random generator drives every choice, so seed 42 always gives the same 5,000 queries and seed 43 gives different ones.
- Variety is measurable: equality appears ~4,200 times but `$gt` only ~420, and 16% of filters are duplicates. The model will learn frequent patterns best.
- The dataset is small: ~290K characters with 53 distinct characters, and the longest query is 152 characters (useful later for choosing context length).

### 1. Tokenizer
- A model only works with numbers. A tokenizer splits text into tokens and gives each one an id: `encode` turns text into ids, `decode` turns ids back into text.
- Mine is character-level and written from scratch: the vocabulary is every character in the data plus an end token, 54 in total. Sorting it makes the ids reproducible.
- The end token (`\n`, id 0) marks where a query ends, so a model can learn to stop instead of running on forever.
- There is no universal tokenizer. Every model family has its own, and a model only works with the tokenizer it was trained with.

### 2. Counting bigram
- Every language model does next token prediction. A bigram looks only at the last character; an LLM looks at the whole text. (Like `th` -> `e` in English: the model learns such patterns from data, nobody writes them.)
- A counting bigram is a 54 x 54 table of "which character follows which". Training is counting, and the table *is* the model. Generating means rolling dice on one row at a time (sampling).
- It is a baseline, not a building block: later models never see this table, they have to beat it. Measured: **2.8% valid JSON** over 1,000 samples, and even those 28 are meaningless (`{"$gete": 17.3}`), so valid JSON alone overstates quality.
- Its limit shows at `}`: whether a query should end depends on characters it cannot see, so it closes brackets it never opened. Details: [docs/concepts/bigram.md](concepts/bigram.md).

### 3. Loss
- Valid JSON rate is too coarse to train with: a query is either valid or not. Loss scores every single prediction, so even a small improvement shows up.
- Loss is measured per token on real data: for each position, `-log` of the probability the model gave to the real next character, averaged over all 297,590 predictions.
- Uniform random model: 3.989 (= log 54). Counting bigram: **1.626**. In plain terms, the bigram gives the right character about 20% on average instead of 1.85%, like choosing among ~5 options instead of 54 (perplexity).
- Loss and valid JSON see different things: the bigram struggles most after digits (numbers are random, nobody can predict them), while the `}` mistakes that break whole queries barely move the average loss.

### 4. Neural bigram
- Training is a loop of four lines: compute the loss, clear old gradients, `loss.backward()` to get a gradient for every weight (autograd), then nudge every weight against its gradient. LLMs are trained with the same loop, just bigger.
- Traced one weight (`$` -> `g`, counted 31.2%): the model started at 1.7%, the gradient kept saying "increase", and it reached 31.0%. The gradient shrinks as the answer gets close.
- Plain gradient descent left rarely seen rows behind (loss 1.671, largest gap 37.5%). Adam gives every weight its own step size, so rare characters learn too: loss **1.627**, the counted table recovered with a 0.0% gap, in 50 steps instead of 300+.
- Same table, same knowledge: valid JSON stays at 2.7%. A better model has to look further back.

### 5a. MLP
- The model now sees the previous 8 characters instead of 1: each character becomes a 16-number embedding, the 8 vectors go side by side into a 128-neuron hidden layer, and an output layer scores the 54 possible next characters. 24,342 parameters, defined as an `nn.Module`.
- Looking back pays off: loss 1.626 -> **0.410** and valid JSON 2.8% -> **29.4%**. Field names like `payment_method` are now spelled right.
- Mini-batches (64 random examples per step) make each step's loss noisy (0.25 to 0.67) while the full-data loss falls smoothly, and training took 4.9 s.
- 8 characters is not enough to remember which field a value belongs to: `{"category": {"$ne": "cancelled"}}` and ratings of 243.56 still appear. Loss is still measured on the training data; 5b checks how much is memorized.

### 5b. Train/validation split
- 10% of the distinct queries are held out and never shown to the model (4,432 train, 568 held out). Splitting by distinct query keeps every copy on one side, so the held-out score is not inflated by duplicates (data leakage).
- The MLP learns rules rather than memorizing: train loss 0.410, validation loss **0.409**. Of 1,000 samples, 330 are valid JSON and 145 also fit the schema; 93 of those are copies of training queries, and 6 match held-out queries it never saw.
- Overfitting made visible: trained on only 200 queries, train loss keeps falling (0.57 -> 0.28) while validation loss bottoms out at step 3,000 (0.50) and then rises (0.54). That turning point is where training should stop.
- Smoothing: no held-out pair was unseen, but a human-typed `{"age":30}` contains `:3`, which never appears in training, so the unsmoothed bigram gives it infinite loss. Adding 1 to every count makes it 2.46 at a tiny cost (train loss 1.626 -> 1.635).

### 6. Self-attention
- One causal self-attention head lets every character look back at the whole query (up to 160 characters) instead of a fixed 8. Each character compares its query with every earlier key, and softmax turns the scores into weights that sum to 1. Position embeddings add the order that attention alone does not know.
- The causal mask hides the characters to the right. Without it the model copies the answer: validation loss fell to 0.0008, yet all 200 generations were empty, because at generation time there is no future to copy from. The mask also lets every position train at once.
- Seeing further is not enough on its own: validation loss **1.031** and 0.2% valid JSON, better than the bigram (1.642) but far behind the 8-character MLP (0.409, 33.0%). Before writing a city name, the head put 66.7% of its weight on an unrelated quote and 0.2% on the `name` field.
- Two things get lost in the weighted average: the current character itself (adding it back alone takes the loss from 1.03 to 0.75) and the order of the last few characters. Residual connections, multiple heads, and a feed-forward layer in step 7 address exactly this.

### 7a. Transformer block
- A transformer block is four standard pieces: multi-head attention (look at several places at once), a residual connection (keep what was there and add to it), a feed-forward layer (process what was seen), and layer norm (keep the numbers in a stable range). Large models use the same recipe with more heads and many more blocks.
- Adding them one at a time and measuring each: residual 0.622 -> 0.484, four heads 0.484 -> 0.345 with valid JSON 29% -> **70%** at the same parameter count (the biggest jump), feed-forward -> 0.306 and 83%.
- Layer norm did nothing for a single block (0.306 -> 0.308); its job is to keep deep stacks stable. Three blocks (167K parameters): validation loss **0.297** and **96.1%** valid JSON, against 0.409 and 33% for the MLP.
- Valid JSON is not the same as a sensible query: some samples repeat a field (`"category"` twice). The six variants took 9 minutes on CPU, mostly training.

### 7b. Valid query rate
- Valid JSON is not a valid query. MongoDB accepted every JSON the transformer wrote (no invented operators), but it also accepts nonsense like `{"price": {"$gte": "elma"}}` and simply returns nothing, so a separate schema check is needed.
- On 1000 generated filters: valid JSON 96.1%, accepted by MongoDB 96.1%, **fits the schema 82.7%**, finds at least one document 77.2%. The real training queries score 100% on every check, which shows the measurement itself is right.
- The most common mistake is a repeated field (49 filters), then values out of range (38) and invented field names like `"rortal"` (25): the model does not always keep track of what it already wrote.
- The trained model is saved to disk: 166,710 parameters take 678 KB (4 bytes per number), so it can be reused without the 9-minute training.
