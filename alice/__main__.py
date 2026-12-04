"""Terminal chat with Alice. Run from the alice/ folder:  python -m alice"""
from . import config, llm


def load_persona():
    """Return the text of persona.md, used as the system message."""
    with open(config.PERSONA_FILE, encoding="utf-8") as f:
        return f.read().strip()


def main():
    # The model remembers nothing between requests. Its "memory" is this list,
    # which we send in full every time: system prompt first, then every turn so far.
    messages = [{"role": "system", "content": load_persona()}]
    print(f"Alice ({config.MODEL}). Ctrl+D to quit, Ctrl+C to stop a reply.\n")

    while True:
        # 1. Read what you type.
        try:
            text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):  # Ctrl+D or Ctrl+C at the prompt
            print()
            break
        if not text:
            continue
        messages.append({"role": "user", "content": text})

        # 2. Stream Alice's reply to the screen as it arrives, keeping the pieces.
        print("alice> ", end="", flush=True)
        pieces = []
        try:
            for piece in llm.stream_chat(messages):
                print(piece, end="", flush=True)
                pieces.append(piece)
        except llm.LLMError as e:
            print(f"\n[error] {e}\n")
            messages.pop()  # forget the question that failed, so you can ask again
            continue
        except KeyboardInterrupt:
            print(" [stopped]", end="")
        print("\n")

        # 3. Remember her reply, so the next request includes it.
        if pieces:
            messages.append({"role": "assistant", "content": "".join(pieces)})
        else:
            messages.pop()  # stopped before she said anything


if __name__ == "__main__":
    main()
