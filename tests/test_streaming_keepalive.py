#!/usr/bin/env python3
"""Tests for SSE immediate flush, keepalives, and client-disconnect handling."""
import copy
import http.client
import json
import os
import socket
import sys
import threading
import time
import unittest
from http.server import ThreadingHTTPServer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import jbproxy  # noqa: E402


class StreamingKeepaliveTest(unittest.TestCase):
    def setUp(self):
        self._cfg = copy.deepcopy(jbproxy.CFG)
        self._orig_chat_with_retry = jbproxy.chat_with_retry
        self.addCleanup(self._restore)
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), jbproxy.Handler)
        self.port = self.srv.server_address[1]
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.srv.server_close)
        self.addCleanup(self.srv.shutdown)
        jbproxy.CFG["sse_keepalive_sec"] = 0.05

    def _restore(self):
        jbproxy.chat_with_retry = self._orig_chat_with_retry
        jbproxy.CFG.clear()
        jbproxy.CFG.update(self._cfg)

    def _fake_chat(self, content="hello"):
        return {
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 123,
            "model": "test-model",
            "choices": [{
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": content},
            }],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        }

    def test_chat_stream_flushes_headers_and_keepalive_before_upstream_finishes(self):
        release = threading.Event()
        entered = threading.Event()

        def slow_chat(*args, **kwargs):
            entered.set()
            release.wait(timeout=2.0)
            return self._fake_chat("done")

        jbproxy.chat_with_retry = slow_chat

        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=1.0)
        self.addCleanup(conn.close)
        payload = json.dumps({
            "model": "test-model",
            "stream": True,
            "messages": [{"role": "user", "content": "hi"}],
        })
        conn.request("POST", "/v1/chat/completions", body=payload,
                     headers={"Content-Type": "application/json"})

        # Must receive HTTP 200 SSE headers and initial role chunk BEFORE slow_chat finishes.
        resp = conn.getresponse()
        self.assertEqual(resp.status, 200)
        self.assertEqual(resp.getheader("Content-Type"), "text/event-stream")

        # Read until we see at least one keepalive comment while upstream is still blocked.
        seen_role = False
        seen_keepalive = False
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline and not (seen_role and seen_keepalive):
            line = resp.fp.readline().decode("utf-8", "replace")
            if '"role": "assistant"' in line:
                seen_role = True
            if line.startswith(": keepalive"):
                seen_keepalive = True

        self.assertTrue(seen_role, "initial assistant role chunk should arrive immediately")
        self.assertTrue(seen_keepalive, "SSE keepalive comment should arrive while upstream is busy")

        release.set()
        rest = resp.read().decode("utf-8", "replace")
        self.assertIn('"content": "done"', rest)
        self.assertIn("data: [DONE]", rest)

    def test_responses_stream_flushes_headers_and_keepalive_before_upstream_finishes(self):
        release = threading.Event()

        def slow_chat(*args, **kwargs):
            release.wait(timeout=2.0)
            return self._fake_chat("resp-ok")

        jbproxy.chat_with_retry = slow_chat

        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=1.0)
        self.addCleanup(conn.close)
        payload = json.dumps({
            "model": "test-model",
            "stream": True,
            "input": "hi",
        })
        conn.request("POST", "/v1/responses", body=payload,
                     headers={"Content-Type": "application/json"})

        resp = conn.getresponse()
        self.assertEqual(resp.status, 200)
        self.assertEqual(resp.getheader("Content-Type"), "text/event-stream")

        seen_keepalive = False
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline and not seen_keepalive:
            line = resp.fp.readline().decode("utf-8", "replace")
            if line.startswith(": keepalive"):
                seen_keepalive = True
        self.assertTrue(seen_keepalive, "SSE keepalive should arrive before slow upstream returns")

        release.set()
        rest = resp.read().decode("utf-8", "replace")
        self.assertIn("event: response.completed", rest)
        self.assertIn("resp-ok", rest)

    def test_client_disconnect_does_not_raise_broken_pipe_or_send_500(self):
        release = threading.Event()
        errors = []
        orig_send_json = jbproxy.Handler._send_json

        def spy_send_json(self_h, obj, code=200):
            if code == 500:
                errors.append((code, obj))
            return orig_send_json(self_h, obj, code)

        jbproxy.Handler._send_json = spy_send_json
        self.addCleanup(setattr, jbproxy.Handler, "_send_json", orig_send_json)

        def slow_chat(*args, **kwargs):
            release.wait(timeout=0.3)
            return self._fake_chat("too-late")

        jbproxy.chat_with_retry = slow_chat

        body = json.dumps({
            "model": "test-model",
            "stream": True,
            "messages": [{"role": "user", "content": "hi"}],
        }).encode()
        sock = socket.create_connection(("127.0.0.1", self.port), timeout=1.0)
        req = (
            f"POST /v1/chat/completions HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{self.port}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\n"
            f"\r\n"
        ).encode() + body
        sock.sendall(req)
        # Wait for first bytes, then close abruptly to simulate a client read timeout.
        sock.recv(256)
        sock.close()
        release.set()
        time.sleep(0.25)

        self.assertEqual(errors, [], f"disconnect should not trigger a 500 response: {errors}")


if __name__ == "__main__":
    unittest.main()
