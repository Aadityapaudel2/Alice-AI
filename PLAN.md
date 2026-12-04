# Alice: skeleton plan

Alice is a personal assistant written from scratch: no LangChain, no agent frameworks, just Python's standard
library talking to the local models that already run on this Mac (through LM Studio at `http://127.0.0.1:1234/v1`).
She lives in `alice/`, separate from Iverson AI (`studio/`), which keeps working as it is.

## The one idea to get right first

Everything goes through **one core loop that emits events**. The terminal, a future web page and a future voice
interface are only different ways of showing those events.

```
 you ──► interface (CLI / web / voice)
              │  user message
              ▼
        agent.run(conversation)  ──yields──►  TextDelta · ToolCall · ToolResult · Done · Error
              │
      ┌───────┼──────────────┬──────────────┐
      ▼       ▼              ▼              ▼
    llm.py  conversation.py  tools/        memory/
   (model)  (history, budget) (actions)    (remember, recall)
```

If `agent.run` never prints and never reads input itself, every later phase is an addition, not a rewrite.

## Folder layout

```
alice/
├── PLAN.md               this file
├── README.md             how to run her (write in phase 0)
├── alice/
│   ├── __init__.py
│   ├── __main__.py       `python -m alice` → terminal chat
│   ├── config.py         model ids, server URL, paths, limits
│   ├── persona.md        who Alice is (her system prompt), plain text you can edit
│   ├── events.py         the event types the core emits
│   ├── llm.py            HTTP client for the model server: streaming, tool calls
│   ├── conversation.py   message history, token budget, trimming, saving
│   ├── agent.py          the loop: ask model → run tools → feed results back → repeat
│   ├── router.py         picks the model for a request (phase 4)
│   ├── tools/
│   │   ├── __init__.py   registry: @tool decorator → JSON schema
│   │   └── basic.py      first tools (time, calculator, read file, run python)
│   ├── memory/
│   │   ├── store.py      SQLite: facts, conversation summaries
│   │   └── search.py     recall: BM25 first, embeddings later
│   └── server.py         HTTP API for a web page (phase 5)
├── tests/                one test file per module, plus scripted conversations
└── data/                 memory.db, transcripts (git-ignored, stays on this Mac)
```

## Phases

Each phase ends with something you can run. Don't start the next one until the "done when" line is true.

### Phase 0: talk to a model (start here)

1. `config.py`: `BASE_URL`, `MODEL = "qwen/qwen3.6-35b-a3b"` (fast; good for iterating), `TIMEOUT`.
2. `llm.py`: one function, `stream_chat(messages, tools=None)`, that POSTs to `/v1/chat/completions` with
   `"stream": true` using `urllib`, reads the server-sent events line by line (`data: {...}` … `data: [DONE]`)
   and yields text pieces. Writing this SSE parser yourself is the first "from scratch" lesson.
3. `__main__.py`: a loop that reads a line, appends it to a list of messages, prints the streamed reply, appends
   the reply. Ctrl+D quits.
4. `persona.md`: a short paragraph that defines Alice. Loaded as the system message.

**Done when:** `python -m alice` streams a reply from Qwen, remembers what you said three turns ago, and says
her name is Alice. Clear errors if LM Studio isn't running or the model isn't loaded.

### Phase 1: a proper conversation

- `events.py` and `agent.py`: move the reply logic out of `__main__.py`; `agent.run()` yields events, the CLI prints them.
- `conversation.py`: a `Conversation` class (messages, add, to_api). Count tokens (rough: chars ÷ 4 to start;
  later the model's `tokenizer.json`). When near the context limit, drop or summarise the oldest turns, never the system prompt.
- Save every conversation to `data/transcripts/YYYY-MM.jsonl`.
- Slash commands in the CLI: `/new`, `/model`, `/save`, `/quit`.

**Done when:** a 100-turn chat doesn't crash on context length, and transcripts are on disk.

### Phase 2: tools and the agent loop

- `tools/__init__.py`: a `@tool` decorator that reads a function's signature and docstring and builds the JSON
  schema the model needs. A registry maps names to functions.
- `llm.py`: pass `tools=` and parse streamed `tool_calls` deltas (arguments arrive in fragments; join them).
- `agent.py`: loop: call the model → if it asked for tools, run them, append results as `role: "tool"`
  messages, call again → stop when it answers in plain text or after `MAX_STEPS` (say 8).
- First tools: `current_time`, `calculate`, `read_file` (only inside folders you allow), `run_python`
  (sandboxed, no network, time limit; Iverson's code checker in `studio/server.py` shows one way).
- Ask before any tool that changes something (writes a file, sends anything). Read-only tools run freely.

**Done when:** "what's 17% of 2,340 and what time is it?" makes two tool calls and one correct answer,
and a broken tool returns an error to the model instead of crashing Alice.

### Phase 3: memory

- `memory/store.py`: SQLite tables for `facts` (text, source, created) and `summaries` (one per finished conversation).
- A `remember(fact)` tool Alice can call, plus `/forget`.
- `memory/search.py`: BM25 written by hand (tokenise, document frequencies, score). Before each turn, recall the
  top few facts and put them in the system message. Swap in embeddings later behind the same `search()` function.
- Optional: index `knowledge/index.json` (your GitHub data) as a read-only memory source.

**Done when:** tell her something on Monday, start a new conversation, and she uses it unprompted on Tuesday.

### Phase 4: choosing the brain

- `router.py`: send coding work to Qwen 35B and hard reasoning to GPT-OSS 120B. Start with simple rules; later
  ask the small model to classify. Only one big model fits in memory at a time, so loading/unloading
  (`lms load` / `lms unload`) is part of the router's job.

**Done when:** `/model auto` picks sensibly and switching models doesn't need you to touch LM Studio.

### Phase 5: other ways to reach her

- `server.py`: a small HTTP server that streams the same events to a web page (server-sent events again,
  this time on the sending side). Bind to `127.0.0.1` until you've added a login.
- Later: voice in (Whisper on MLX) and voice out (a local TTS), image/video by calling the existing `bin/image`
  and `bin/video` as tools.

### Phase 6 and ongoing: tests and evals

- Unit tests for the pieces that are pure logic: SSE parsing, tool schema generation, token budgeting, BM25.
- `tests/scenarios/`: scripted conversations with expected behaviour (did she call the right tool? did she
  recall the fact?). Run them after every change to persona, router or model.

## Decisions to make early

| Question | Suggested default | Why |
|---|---|---|
| How to reach the model | LM Studio's OpenAI-style HTTP API | Already running; the same code works with any other server later. Calling `mlx-lm` in-process is a later option behind `llm.py`. |
| Tool calling | The API's native `tools` field | Qwen 3.6 and GPT-OSS both support it. Writing your own text-based tool format is a good later exercise. |
| Dependencies | Standard library only | Matches "from scratch" and `studio/server.py`; add a package only when it saves real work. |
| Default model while building | Qwen 35B-A3B | Loads and answers much faster than the 120B. |
| Where data lives | `alice/data/`, git-ignored | Conversations and memories stay on this Mac. |

## What to do first, today

1. Create `alice/alice/` with `__init__.py`, `config.py` and `persona.md`.
2. Write `llm.py` with a non-streaming call first (`"stream": false`), print the reply, and confirm the round trip.
3. Switch it to streaming and write the SSE parser.
4. Wrap it in the REPL in `__main__.py`.

That is Phase 0, roughly 100 lines in total.
