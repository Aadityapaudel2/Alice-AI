"""Talks to the model server. The only module that knows about HTTP.

Alice's own model server (model/serve.py, Phase 8) speaks the standard "chat completions" protocol:
POST a JSON list of messages to /v1/chat/completions and get the model's reply back,
either all at once or streamed piece by piece.
"""
import json
import socket
import urllib.error
import urllib.request

from . import config


class LLMError(Exception):
    """Raised with a clear, human-readable message: server not running, model not loaded, bad response."""


# ---------------------------------------------------------------- step 1: send a request

def _post(path, payload):
    """POST `payload` as JSON to BASE_URL + path and return the open HTTP response.

    The caller reads the response (all at once, or line by line when streaming) and must close it,
    which `with _post(...) as response:` does automatically.
    """
    request = urllib.request.Request(
        config.BASE_URL + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        return urllib.request.urlopen(request, timeout=config.TIMEOUT)
    except urllib.error.HTTPError as e:
        # The server answered, but with an error (unknown model, bad request...). Show its own message.
        raise LLMError(f"The model server returned {e.code}: {_error_message(e.read())}") from None
    except urllib.error.URLError as e:
        # Nothing answered at that address at all.
        raise LLMError(
            f"Can't reach the model server at {config.BASE_URL} ({e.reason}). "
            "Is Alice's model server (model/serve.py) running?"
        ) from None
    except socket.timeout:
        raise LLMError(f"The model server didn't answer within {config.TIMEOUT} seconds.") from None


def _error_message(body):
    """Pull the human-readable part out of an error response, whatever shape it has."""
    text = body.decode("utf-8", "replace") if isinstance(body, bytes) else str(body)
    try:
        error = json.loads(text).get("error", text)
    except (ValueError, AttributeError):
        return text.strip()[:300]
    if isinstance(error, dict):
        error = error.get("message", error)
    return str(error)[:300]


def _payload(messages, stream):
    """The JSON body both kinds of request share."""
    return {
        "model": config.MODEL,
        "messages": messages,
        "temperature": config.TEMPERATURE,
        "stream": stream,
    }


# ---------------------------------------------------------------- step 2: one full reply

def chat(messages):
    """Send `messages` (a list of {"role": ..., "content": ...}) and return the whole reply as text.

    Simple, but you see nothing until the model has finished writing.
    """
    with _post("/chat/completions", _payload(messages, stream=False)) as response:
        body = json.load(response)
    try:
        return body["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, TypeError):
        raise LLMError(f"Unexpected reply from the model server: {str(body)[:300]}") from None


# ---------------------------------------------------------------- step 3: streaming

def parse_sse(lines):
    """Turn raw Server-Sent Events lines (bytes) into parsed JSON objects. Stops at `data: [DONE]`.

    A stream looks like this, one event per line with blank lines between them:
        data: {"choices": [{"delta": {"content": "Hel"}}]}

        data: {"choices": [{"delta": {"content": "lo"}}]}

        data: [DONE]
    Lines starting with ":" are comments (servers send them as keep-alives).
    """
    for raw in lines:
        line = raw.decode("utf-8").strip()
        if not line.startswith("data:"):
            continue  # blank separators, comments, and fields we don't use (event:, id:)
        data = line[len("data:"):].strip()
        if data == "[DONE]":
            return
        yield json.loads(data)


def stream_chat(messages):
    """Like `chat`, but yield the reply in pieces as the model writes it."""
    try:
        with _post("/chat/completions", _payload(messages, stream=True)) as response:
            for event in parse_sse(response):  # iterating an HTTP response gives one line at a time
                if "error" in event:
                    raise LLMError(f"The model server reported an error: {_error_message(json.dumps(event))}")
                choices = event.get("choices") or []
                if not choices:
                    continue  # some events only carry usage statistics
                piece = (choices[0].get("delta") or {}).get("content")
                if piece:
                    yield piece
    except socket.timeout:
        raise LLMError(f"The model server stopped sending for {config.TIMEOUT} seconds.") from None
    except ValueError as e:  # json.loads failed: the server sent something that isn't JSON
        raise LLMError(f"Couldn't read the model server's stream: {e}") from None
