"""Talks to the model server. The only module that knows about HTTP.

Phase 0 steps (see PLAN.md):
  1. Write `chat()` (no streaming) and check you get a reply.
  2. Write `stream_chat()`: same request with "stream": true, parsed line by line.
"""
import http.client
import json
import urllib.error
import urllib.request

from . import config


class LLMError(Exception):
    """Raised with a clear, human-readable message: server not running, model not loaded, bad response."""


def _post(path, payload):
    """POST JSON and return the response. The caller closes it."""
    request = urllib.request.Request(
        config.BASE_URL.rstrip("/") + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        return urllib.request.urlopen(request, timeout=config.TIMEOUT)
    except urllib.error.HTTPError as exc:
        exc.close()
        raise LLMError(
            f"Model server returned HTTP {exc.code}. Check ALICE_BASE_URL "
            f"and that model {config.MODEL!r} is loaded."
        ) from exc
    except (urllib.error.URLError, OSError) as exc:
        raise LLMError(
            f"Cannot reach {config.BASE_URL}. Check that LM Studio's server is running."
        ) from exc


def chat(messages):
    """Send the conversation and return a single, non-streamed text reply."""
    payload = dict(model=config.MODEL, messages=messages,
                   temperature=config.TEMPERATURE, stream=False)
    with _post("/chat/completions", payload) as response:
        try:
            content = json.load(response)["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMError("Invalid chat completion from the model server.") from exc
        except (OSError, http.client.HTTPException) as exc:
            raise LLMError("Interrupted while reading the model reply.") from exc
    if not isinstance(content, str):
        raise LLMError("The model server did not return a text reply.")
    return content


def stream_chat(messages):
    """Like `chat`, but yield the reply in pieces as the model writes it.

    The server sends Server-Sent Events, one per line:
        data: {"choices": [{"delta": {"content": "Hel"}}]}
        data: {"choices": [{"delta": {"content": "lo"}}]}
        data: [DONE]

    TODO:
      - POST with "stream": True
      - read the response line by line (it is bytes: decode, strip)
      - skip blank lines; stop at "data: [DONE]"
      - json-parse what follows "data: " and yield delta.get("content") when it is not empty
    """
    raise NotImplementedError
    yield  # makes this a generator; remove once implemented
