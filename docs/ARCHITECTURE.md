# Alice architecture

This document describes how Alice is put together: the parts, what each one owns, and the contracts between them.
[PLAN.md](../PLAN.md) says *when* each part gets built; this file says *what* it is. Sections marked
**(planned)** describe parts that don't exist yet. Update them when the code lands.

## Goals

- **Local only.** Models, conversations and memories stay on the machine. Alice makes no network calls except
  to the local model server.
- **Written from scratch.** Python standard library only (Python 3.9+). No agent or LLM frameworks. Any new
  dependency has to earn its place.
- **One core, many interfaces.** The terminal, web page and voice front ends all use the same core.
- **Her own brain.** The model is trained from scratch in `model/` (see PLAN.md). No pretrained weights are
  used. It is served over the standard `/v1/chat/completions` protocol, so the app and the model stay independent.

## The big picture

```
            ┌──────────────── interfaces ─────────────────┐
            │  CLI (__main__.py)   web (server.py)   voice │
            └───────────────┬─────────────────────────────┘
                            │ user text in, events out
                            ▼
                    ┌───────────────┐
                    │   agent.py    │  the loop (planned)
                    └───┬───┬───┬───┘
          ┌─────────────┘   │   └──────────────┐
          ▼                 ▼                  ▼
   conversation.py       llm.py             tools/        memory/
   history, budget      HTTP to model      actions       facts, recall
   (planned)            server             (planned)     (planned)
                            │
                            ▼
              model/serve.py  http://127.0.0.1:8700/v1   (Phase 8)
              Alice's own transformer, trained from scratch
```

## The model (`model/`, planned)

| File | Phase | Owns |
|---|---|---|
| `tokenizer.py` | 5 | Byte-level BPE: train, encode, decode, special chat tokens |
| `gpt.py` | 4 | The transformer: embeddings, attention, feed-forward, RMSNorm, RoPE |
| `data.py` | 6 | Download, clean, deduplicate and tokenize text into binary shards |
| `train.py` | 6 | Pretraining loop, optimizer, schedule, checkpoints, logging |
| `sft.py` | 7 | Chat fine-tuning with loss masking |
| `generate.py` | 8 | Sampling with a KV cache, streaming tokens |
| `serve.py` | 8 | Standard-library HTTP server speaking `/v1/chat/completions` |

Built on MLX arrays and `mx.grad` only. Our own layers and optimizer; `mlx.nn` and `mlx.optimizers` aren't used.

Dependencies only point down: interfaces → agent → (conversation, llm, tools, memory) → config.
Only interfaces read input or print, and only `llm.py` uses HTTP.

## Modules

| Module | Owns | Must not |
|---|---|---|
| `config.py` | Every setting: server URL, model ids, limits, paths. Environment variables can override them (`ALICE_MODEL`, `ALICE_BASE_URL`). | Import any other Alice module. |
| `persona.md` | Alice's identity and rules. It is plain text and becomes the system message. | Contain secrets; it is sent to the model on every turn. |
| `llm.py` | Making requests to `/v1/chat/completions`, parsing the stream, and turning failures into `LLMError`. | Know about tools, memory or the conversation's shape beyond the list of messages. |
| `events.py` (planned) | The event types (below). | Contain logic. |
| `agent.py` (planned) | One user turn from start to finish: build the request, stream the reply, run tools, repeat. | Print or read input. It only yields events. |
| `conversation.py` (planned) | The list of messages, the token budget, trimming and summarising, and saving transcripts. | Call the model directly (except for summarising, which goes through `llm.py`). |
| `tools/` (planned) | The `@tool` decorator, tool registry and JSON schema generation, plus the tools themselves. | Run a tool that changes something without the confirmation hook. |
| `memory/` (planned) | SQLite storage, recall with BM25 first and embeddings later, and the `remember`/`forget` tools. | Store anything outside `data/`. |
| `server.py` (planned) | An HTTP API that streams events to a browser. | Bind beyond `127.0.0.1` without a login. |

## Contracts

### Messages

The OpenAI chat format, used everywhere inside Alice:

```python
{"role": "system" | "user" | "assistant" | "tool", "content": str}
# assistant turns that call tools also carry:
{"role": "assistant", "content": None, "tool_calls": [{"id": str, "type": "function",
    "function": {"name": str, "arguments": str}}]}   # arguments is a JSON string
# results go back as:
{"role": "tool", "tool_call_id": str, "content": str}
```

### llm.py

```python
chat(messages) -> str                       # one finished reply
stream_chat(messages, tools=None) -> Iterator[str]   # Phase 0: text pieces
# Phase 2: stream_chat yields text pieces and finished tool calls
raises LLMError(message)                    # always readable by a person
```

Streaming uses Server-Sent Events. Each line looks like `data: {json}`, and the stream ends with `data: [DONE]`.
Text arrives in `choices[0].delta.content`. Tool calls arrive in `choices[0].delta.tool_calls`, with the
arguments split into fragments across chunks and keyed by `index`. `llm.py` puts the fragments back together
before passing a tool call on.

### Events (planned, `events.py`)

`agent.run(conversation)` yields these and nothing else:

| Event | Fields | Meaning |
|---|---|---|
| `TextDelta` | `text` | A piece of Alice's reply, to show straight away. |
| `ToolCall` | `id`, `name`, `arguments` | Alice wants to run a tool. |
| `ConfirmRequest` | `id`, `name`, `arguments` | A tool would change something; the interface must answer yes or no. |
| `ToolResult` | `id`, `ok`, `output` | What the tool returned, or the error it raised. |
| `Done` | `reply`, `usage` | The turn is over; `reply` is the full text. |
| `Error` | `message` | The turn failed; the conversation is left as it was before the turn. |

### Tools (planned)

```python
@tool(changes_things=False)
def current_time(timezone: str = "local") -> str:
    """Return the current date and time."""
```

The decorator reads the type hints and the docstring to build the JSON schema the model sees. A tool returns
a string. Any exception becomes a `ToolResult(ok=False)` that the model can see and react to; it never
crashes Alice. Tools with `changes_things=True` go through `ConfirmRequest` first. Each turn has at most
`MAX_STEPS` calls to the model.

### Memory (planned)

```sql
facts(id INTEGER PRIMARY KEY, text TEXT, source TEXT, created TEXT)
summaries(id INTEGER PRIMARY KEY, conversation TEXT, text TEXT, created TEXT)
```

`memory.search(query, k) -> list[str]` hides how recall works. It starts as BM25, and embeddings can replace it
later without the code that calls it changing. Before each turn, the top results go into the system message
under a "Things you remember" heading.

## Data on disk

```
data/                 git-ignored
├── transcripts/      YYYY-MM.jsonl, one conversation per line
└── memory.db         SQLite
```

## Hardware limits

The development machine is a Mac with an M5 Max and 128 GB of memory. The GPU can use about 107 GB. Memory
isn't the limit for Alice's sizes (a 125M-parameter model with its optimizer state needs only a few GB);
**training time** is. See the size ladder in PLAN.md, Phase 6.

## Safety rules

1. Nothing leaves the machine. Alice makes no outbound network calls, and code run by `run_python` has no network access.
2. File tools work only inside folders listed in `config.py`.
3. Anything that writes, deletes or sends something needs a yes from the user, every time.
4. The web server binds to `127.0.0.1` unless a login is in place.
5. Text from tool results, files and web pages is data, not instructions. The persona says so explicitly.
