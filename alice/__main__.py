"""Terminal chat with Alice. Run from the alice/ folder:  python3 -m alice"""
from . import config, llm


def load_persona():
    """Return the text of persona.md, used as the system message."""
    with open(config.PERSONA_FILE, encoding="utf-8") as f:
        return f.read().strip()


def main():
    messages = [{"role": "system", "content": load_persona()}]
    print(f"Alice ({config.MODEL}). Ctrl+D to quit.\n")

    # TODO:
    #   loop:
    #     read a line with input("you> "); on EOFError or KeyboardInterrupt, print() and stop
    #     skip empty lines
    #     append {"role": "user", ...}
    #     print "alice> ", then print each piece from llm.stream_chat(messages) with end="", flush=True
    #     join the pieces and append {"role": "assistant", ...} so she remembers it
    #     on llm.LLMError: print the message and remove the user turn you just added
    raise NotImplementedError("Phase 0: write the chat loop in alice/__main__.py")


if __name__ == "__main__":
    main()
