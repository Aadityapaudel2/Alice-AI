"""Talks to the model server. The only module that knows about HTTP.

Phase 0 steps (see PLAN.md):
  1. Write `chat()` (no streaming) and check you get a reply.
  2. Write `stream_chat()`: same request with "stream": true, parsed line by line.
"""
import json
import urllib.error
import urllib.request

from . import config


class LLMError(Exception):
    """Raised with a clear, human-readable message: server not running, model not loaded, bad response."""


def _post(path, payload):
    """POST `payload` as JSON to BASE_URL + path and return the open response.

    TODO:
      - build a urllib.request.Request with method="POST" and Content-Type: application/json
      - open it with config.TIMEOUT
      - turn urllib.error.URLError (server not running) and HTTPError (bad model id, etc.)
        into LLMError with a message that tells you what to fix
    """
    raise NotImplementedError


def chat(messages):
    """Send `messages` (a list of {"role": ..., "content": ...}) and return the reply text.

    TODO: POST to /chat/completions with model, messages, temperature, "stream": False,
    then read the JSON and return body["choices"][0]["message"]["content"].
    """
    raise NotImplementedError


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
