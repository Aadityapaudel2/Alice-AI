"""Talks to the model server. The only module that knows about HTTP.

Alice's own model server (model/serve.py, Phase 8) speaks the standard "chat completions" protocol:
POST a JSON list of messages to /v1/chat/completions and get the model's reply back,
either all at once or streamed piece by piece.
"""
import http.client
import json
import socket
import urllib.error
import urllib.request

from . import config


class LLMError(Exception):
    """Raised with a clear, human-readable message: server not running, model not loaded, bad response."""


# ---------------------------------------------------------------- step 1: send a request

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
