# Alice

A personal AI assistant written from scratch in standard-library Python. It runs entirely on your own machine
on top of local models served by [LM Studio](https://lmstudio.ai).

- **[PLAN.md](PLAN.md)**: the roadmap, phase by phase, with a "done when" check for each
- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**: the parts, what each one owns, and the contracts between them

Status: **Phase 0** (talk to a model). Non-streaming chat is implemented;
streaming and the terminal chat loop are still TODOs.

## Run

Requirements: Python 3.9+ and LM Studio with its local server on.

1. In LM Studio, load `qwen/qwen3.6-35b-a3b`, or another model and set `ALICE_MODEL` to its id.
2. From the repository folder:

```bash
python3 -c "from alice.llm import chat; print(chat([{'role': 'user', 'content': 'Hello!'}]))"
```

Settings are in `alice/config.py`, and who Alice is lives in `alice/persona.md`. Conversations and memories
will go in `data/`, which is never committed.

Run the client tests without a model server: `python3 -m unittest discover -s tests`.

## License

Apache 2.0. See [LICENSE](LICENSE).
