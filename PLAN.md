# Alice: plan

Alice is a language model built **entirely from scratch**: her own tokenizer, her own neural network, trained
from random numbers on this Mac, then taught to chat and given abilities. No pretrained models: no Qwen, no
GPT-OSS, no Llama, no downloaded weights of any kind. Every number in her "brain" comes from training we run.

## What "from scratch" means here

| We write ourselves | We use as-is | Why |
|---|---|---|
| Autograd (by hand first, to understand it) | Python, NumPy | Arrays and maths, nothing AI-specific |
| The tokenizer (BPE) | **MLX** (Apple's GPU array library) from Phase 3 on | Turns `a @ b` into GPU work. Writing GPU kernels yourself is a separate field, and training on the CPU would be roughly 100× too slow |
| The transformer, layer by layer | Public text datasets | A model learns from text; we can't write billions of words |
| The training loop, optimizer, schedules | | |
| Sampling, KV cache, the inference server | | |
| Chat training, tools, memory | | |

MLX's built-in `mlx.nn` layers and optimizers are off limits: we write our own versions. We use only its
arrays, its maths and its `mx.grad`, and only after writing our own autograd in Phase 1 so we know what it does.

## Be realistic about the result

The Mac (M5 Max, 128 GB) can train a model of **10 to 150 million parameters** in hours to days. That's the size
of GPT-2 (2019). Expect:

- **After pretraining:** fluent, grammatical English with a recognisable style. Weak on facts, easily confused, no real reasoning.
- **After chat training:** she answers in turns, knows she is Alice and follows simple instructions. Small talk works; anything hard doesn't.
- **What she won't be:** anywhere near Qwen or GPT-OSS. They were trained on 10,000+ times more compute.

Alice's value is that **you understand and own every part of her**, and every phase makes her measurably better.

## The phases

Each phase ends with something you can run and a **done when** check. Don't skip ahead. Each phase is the
foundation the next one stands on. Rough times assume a few evenings a week.

```
 1 Neurons & autograd ─► 2 Language models ─► 3 GPU (MLX) ─► 4 Transformer ─► 5 Tokenizer
                                                                                      │
 9 New abilities ◄─ 8 Bring her to life ◄─ 7 Teach her to chat ◄─ 6 Pretrain Alice-base
```

### Phase 1: neurons and autograd (1 to 2 weeks)

**Learn:** neuron, layer, activation, loss, gradient, chain rule, backpropagation, gradient descent.
Maths to review: derivatives and the chain rule; vectors and the dot product.

**Build** (pure Python, in `learn/`):
1. `01_xor.py`: a network that learns XOR with hand-written gradients. *(Provided. Run it, then break it on purpose: change the learning rate, hidden size, activation.)*
2. `02_autograd.py`: a `Value` class that records every `+`, `*`, `tanh` and `exp` it takes part in, then `backward()` walks that graph in reverse and fills in every `.grad` with the chain rule.
3. `03_mlp.py`: `Neuron`, `Layer` and `MLP` classes built on `Value`, trained on a small dataset.

**Done when:** your autograd's gradients match **numerical gradients** (nudge each input by 0.0001 and measure
the change) to 5 decimal places, and your MLP solves XOR using `backward()` instead of hand-written maths.

### Phase 2: language models, the simple way (1 to 2 weeks)

**Learn:** what a language model *is* (a probability for every possible next token), tokens, softmax,
cross-entropy loss, embeddings, train/validation split, overfitting, sampling and temperature.

**Build** (NumPy, character level, on a small text such as a book from Project Gutenberg):
1. **Bigram by counting:** count how often each character follows each other one, turn the counts into probabilities and sample. No training involved.
2. **Neural bigram:** the same thing learned by gradient descent. It should reach the same loss as counting, which proves the training works.
3. **MLP language model:** look at the last 3 to 8 characters through an embedding table and a hidden layer. This is Bengio et al.'s 2003 model, the ancestor of every LLM.

**Done when:** you can print the validation loss for all three (each beating the last), and the MLP generates
text that looks like the book's style even though the words are often nonsense.

### Phase 3: move to the GPU with MLX (1 week)

**Learn:** tensors and shapes, broadcasting, batching, why the GPU is fast, the Adam optimizer, learning-rate warmup and decay, weight initialisation.

**Build:** rewrite the Phase 2 MLP in MLX arrays. Write **your own** Adam and learning-rate schedule. Check
that `mx.grad` gives the same gradients as your Phase 1 autograd on a small example.

**Done when:** same loss as Phase 2, at least 20× faster, with batches of 64 or more.

### Phase 4: the transformer (2 to 3 weeks; the heart of it all)

**Learn and build, one piece at a time,** each tested on its own:
1. **Self-attention (one head):** each position makes a *query*, *key* and *value*; query·key scores say how much each earlier position matters; softmax them and take a weighted sum of values.
2. **Causal mask:** a position may only look backwards, never at the future it's trying to predict.
3. **Multi-head attention:** several attention heads in parallel, each free to learn a different pattern.
4. **Feed-forward block:** a 2-layer MLP applied to each position.
5. **Residual connections and RMSNorm:** what lets you stack many blocks deep and still train.
6. **Position information:** learned position embeddings first, then **RoPE** (rotary embeddings, what modern models use).
7. **The full GPT:** embedding → N blocks → norm → output layer.

Train a character-level model (about 10M parameters) on a small corpus such as the complete works of Shakespeare.

**Done when:** validation loss is clearly below the Phase 2 MLP's, and samples have real words, character names and dialogue structure.

### Phase 5: the tokenizer (1 week)

**Learn:** why characters are inefficient and whole words don't work; **byte-pair encoding** (BPE): start with
the 256 possible bytes, then repeatedly merge the most common adjacent pair into a new token.

**Build** `model/tokenizer.py`: train BPE on a sample of the pretraining text (vocabulary of about 16,000), with
`encode` and `decode`, save and load, and **special tokens** reserved for chat (`<|user|>`, `<|alice|>`, `<|end|>`).

**Done when:** `decode(encode(text)) == text` for any text, emoji and every language included, and an average English word is about 1.3 tokens.

### Phase 6: pretrain Alice-base (2 to 4 weeks, mostly the Mac working overnight)

**Learn:** scaling laws (about 20 training tokens per parameter is a good balance), data quality, memory
budgeting, checkpoints, gradient accumulation, mixed precision, and reading loss curves.

**Build:**
1. **Data pipeline** (`model/data.py`): download public text, clean it, deduplicate it, tokenize it and store it as compact binary shards on disk.
   Suggested sources, all human-written: **FineWeb-Edu** (educational web pages), **Wikipedia**, **Project Gutenberg** (books).
2. **Training script** (`model/train.py`): config file, logging, validation every N steps, checkpoint save and **resume**, and sample text printed as it trains.
3. **A ladder of sizes.** Never start with the big one:

| Model | Parameters | Training tokens | Rough time on this Mac | Purpose |
|---|---|---|---|---|
| alice-tiny | ~1M | 20M | minutes | Does everything run? Can it memorise a tiny dataset? |
| alice-small | ~10M | 200M | 1 to 2 hours | First real result; tune the learning rate here |
| alice-medium | ~40M | 1B | about half a day | Check gains carry over as size grows |
| alice-base | ~125M | 2.5B | 2 to 4 days | The real Alice |

*(These times are estimates. You'll measure your own tokens per second at alice-tiny and recalculate.)*

**Done when:** alice-base writes coherent paragraphs on a topic you give it, and her validation loss beats alice-medium's.

### Phase 7: teach her to chat (1 to 2 weeks)

A pretrained model only *continues text*. Chat training shows her thousands of conversations in a fixed format:

```
<|user|>What's the capital of France?<|end|><|alice|>Paris.<|end|>
```

**Learn:** supervised fine-tuning (SFT), chat templates, **loss masking** (learning only from Alice's turns, not
the user's), low learning rates, and how fine-tuning can make a model forget what it learned before.

**Build** `model/sft.py`. Use human-written conversation datasets (**OpenAssistant**, **Dolly 15k**) plus about
a hundred conversations you write yourself about who Alice is.

**Done when:** in a chat she stays in turn, stops at `<|end|>`, says her name is Alice, and gives short, relevant answers to simple questions.

### Phase 8: bring her to life (1 to 2 weeks)

**Learn:** autoregressive generation, temperature, top-k and top-p sampling, the **KV cache** (why generating
the 500th token shouldn't redo the work for the first 499), and stop tokens.

**Build:**
1. `model/generate.py`: generation with a KV cache and the sampling options above, streaming one token at a time.
2. `model/serve.py`: a small HTTP server (standard library) that speaks the same `/v1/chat/completions`
   protocol, streaming included. **The chat app in `alice/` already speaks it**: `python -m alice` then talks
   to her own brain with no changes.

**Done when:** `python -m alice` chats with Alice's own model, replies start in under a second, and the KV cache makes generation at least 5× faster than without it.

### Phase 9: new abilities (ongoing)

Each of these is its own project. Pick in any order:

- **Better answers: preference tuning (DPO).** Write pairs of better and worse answers and train her to prefer the better one.
- **Tools:** train on conversations where she writes `<|tool|>calculate(17*23)<|end|>`. The app runs it and feeds back the result. Even a small model can learn to call a calculator.
- **Memory:** the app looks up facts in a database and puts the matching ones in her prompt. BM25 search is written by hand; later, train your own small embedding model.
- **Longer context:** train with longer sequences and extend RoPE.
- **Specialist skills:** continue pretraining on code, maths, or your own notes.
- **Bigger Alice:** once everything works at 125M, scaling up is mostly a matter of time and patience.

## Ground rules

1. **Test every piece on its own** before connecting it to the others: shapes, gradients, round trips.
2. **Overfit a tiny batch first.** If a model can't memorise 10 examples, it has a bug. Find it before spending a night training.
3. **Write down every training run** (`runs/NOTES.md`): config, loss, what you learned.
4. **Commit after every "done when".**

## Where the code goes

```
alice/
├── learn/        Phases 1 to 3: small, standalone exercises
├── model/        Phases 4 to 8: tokenizer, GPT, data, training, generation, server
├── alice/        the chat app (already working; talks to any /v1/chat/completions server)
├── tests/
├── data/         datasets and tokenized shards (git-ignored, large)
└── checkpoints/  trained weights (git-ignored, large)
```
