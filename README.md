# Alice

A personal AI assistant written from scratch in standard-library Python. It runs entirely on your own machine
on top of local models served by [LM Studio](https://lmstudio.ai).

- **[PLAN.md](PLAN.md)**: the roadmap, phase by phase, with a "done when" check for each
- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**: the parts, what each one owns, and the contracts between them

Status: **Phase 0** (talk to a model). The files are stubs with TODOs to fill in.

## Run

Requirements: Python 3.9+ and LM Studio with its local server on.

1. In LM Studio, load `qwen/qwen3.6-35b-a3b`, or another model and set `ALICE_MODEL` to its id.
2. From the repository folder:

```bash
python3 -m alice
```

Settings are in `alice/config.py`, and who Alice is lives in `alice/persona.md`. Conversations and memories
go in `data/`, which is never committed.

## License

Apache 2.0. See [LICENSE](LICENSE).
