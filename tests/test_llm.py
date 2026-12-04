"""Tests for llm.py. They need no model server: run `pytest` from the alice/ folder."""
import io
import json

import pytest

from alice import config, llm


def sse(*events):
    """Build a fake streamed response body from Python objects (or the string "[DONE]")."""
    lines = []
    for e in events:
        lines.append("data: " + (e if isinstance(e, str) else json.dumps(e)))
        lines.append("")  # servers put a blank line between events
    return io.BytesIO("\n".join(lines).encode("utf-8"))


def delta(**fields):
    return {"choices": [{"delta": fields}]}


def test_parse_sse_skips_blanks_and_comments_and_stops_at_done():
    body = io.BytesIO(b': keep-alive\n\ndata: {"a": 1}\n\nevent: x\ndata: {"b": 2}\ndata: [DONE]\ndata: {"c": 3}\n')
    assert list(llm.parse_sse(body)) == [{"a": 1}, {"b": 2}]


def test_stream_chat_yields_only_text(monkeypatch):
    body = sse(
        delta(role="assistant", reasoning="thinking..."),  # reasoning models think first: not shown
        delta(content="Hel"),
        delta(content="lo"),
        {"choices": [], "usage": {"total_tokens": 5}},     # usage-only event
        "[DONE]",
    )
    monkeypatch.setattr(llm, "_post", lambda path, payload: body)
    assert list(llm.stream_chat([{"role": "user", "content": "hi"}])) == ["Hel", "lo"]


def test_stream_chat_turns_server_errors_into_llmerror(monkeypatch):
    body = sse({"error": {"message": "model crashed"}})
    monkeypatch.setattr(llm, "_post", lambda path, payload: body)
    with pytest.raises(llm.LLMError, match="model crashed"):
        list(llm.stream_chat([]))


def test_unreachable_server_gives_a_helpful_error(monkeypatch):
    monkeypatch.setattr(config, "BASE_URL", "http://127.0.0.1:9/v1")  # nothing listens on port 9
    with pytest.raises(llm.LLMError, match="model server"):
        llm.chat([{"role": "user", "content": "hi"}])
