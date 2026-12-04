import io
import json
import unittest
import urllib.error
from unittest.mock import patch

from alice import config, llm


class ChatTests(unittest.TestCase):
    @patch("alice.llm.urllib.request.urlopen")
    def test_request_and_reply(self, open_url):
        reply = io.BytesIO(b'{"choices":[{"message":{"content":"Hello!"}}]}')
        open_url.return_value = reply
        messages = [{"role": "user", "content": "Salut!"}]
        with patch.object(config, "BASE_URL", "http://localhost:1234/v1/"):
            self.assertEqual(llm.chat(messages), "Hello!")
        request, = open_url.call_args.args
        self.assertEqual(request.full_url, "http://localhost:1234/v1/chat/completions")
        self.assertEqual(request.get_method(), "POST")
        self.assertEqual(request.get_header("Content-type"), "application/json")
        self.assertEqual(json.loads(request.data), dict(
            messages=messages, stream=False, model=config.MODEL, temperature=config.TEMPERATURE))
        self.assertEqual(open_url.call_args.kwargs["timeout"], config.TIMEOUT)
        self.assertTrue(reply.closed)

    @patch("alice.llm.urllib.request.urlopen")
    def test_invalid_response(self, open_url):
        for raw in (b"not JSON", b'{"choices":[]}', b'{"choices":[{"message":{"content":null}}]}'):
            with self.subTest(raw=raw):
                open_url.return_value = io.BytesIO(raw)
                with self.assertRaises(llm.LLMError):
                    llm.chat([])
                self.assertTrue(open_url.return_value.closed)

    @patch("alice.llm.urllib.request.urlopen")
    def test_server_errors(self, open_url):
        for error, hint in [
            (urllib.error.URLError("connection refused"), "LM Studio"),
            (urllib.error.HTTPError("http://localhost", 404, "", {}, io.BytesIO()), "HTTP 404"),
        ]:
            with self.subTest(error=error):
                open_url.side_effect = error
                with self.assertRaisesRegex(llm.LLMError, hint):
                    llm.chat([])
