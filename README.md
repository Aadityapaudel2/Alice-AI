# Alice

A language model built entirely from scratch: her own tokenizer and her own transformer, trained from random
numbers on a Mac with Apple's MLX, then taught to chat. No pretrained models or downloaded weights.

- **[docs/how-ai-is-built.html](docs/how-ai-is-built.html)**: start here if you're new to AI. A beginner's guide, from "what is AI?" to how a chatbot is trained (open it in a browser)
- **[PLAN.md](PLAN.md)**: the nine phases, what to learn and build in each, and a "done when" check for every one
- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**: the parts, what each one owns, and the contracts between them

**Status:** Phase 1 (neurons and autograd). The exercises are in `learn/`.
The chat app in `alice/` is ready and waits for Alice's own model server (Phase 8).

## Setup

Requirements: Python 3.12 (3.9+ works for the chat app) on an Apple-silicon Mac.

```bash
python3.12 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
```

Each new Terminal session: `source .venv/bin/activate` from this folder.

## What goes into Alice's first pretrained model?

![Alice-base pretraining: prepare text, encode tokens, train by predicting the next token, then check and save the model.](docs/pretraining.svg)

“Pretrained” describes the **output** here: a base model that can continue text, before it
is taught to follow chat instructions. Alice starts with random weights.

1. **Prepare text.** Start with a small corpus you have permission to train on. Remove duplicates,
   then set aside whole documents for validation before fitting the tokenizer.
2. **Encode tokens.** Fit Alice's tokenizer on training text only; use it unchanged on validation
   text. For a sequence `A B C D`, the inputs are `A B C` and the targets are `B C D`.
3. **Prove the training loop works.** Train a small causal transformer on one tiny batch first.
   Each position must predict its target without seeing it. If the loss won't fall on that batch,
   debug before spending an evening on the full corpus.
4. **Train, check, and save.** Train on fresh batches and track loss on the same held-out documents.
   Save the weights, model settings, and tokenizer together; keep the optimizer state and step
   for resuming. Reload the checkpoint and generate a short continuation before scaling up.

**Start today:** run the two Phase 1 exercises below. The diagram is the path to
[Phase 6 in the roadmap](PLAN.md), not a claim that a trained checkpoint is available.

## Run

```bash
python learn/01_xor.py      # Phase 1: a neural network learning XOR, gradients by hand
python learn/02_autograd.py # Phase 1: your autograd engine, checked against numerical gradients
pytest                      # tests
```

From Phase 8, `python -m model.serve` starts Alice's model and `python -m alice` chats with her.
Datasets go in `data/` and trained weights in `checkpoints/`; both are large and never committed.

Settings are in `alice/config.py`, and who Alice is lives in `alice/persona.md`.

Run the client tests without a model server: `python3 -m unittest discover -s tests` (or `pytest`, which runs them all).

## License

Apache 2.0. See [LICENSE](LICENSE).
