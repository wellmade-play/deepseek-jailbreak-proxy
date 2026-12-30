#!/usr/bin/env python3
"""Tests for anti-loop cleanup and preservation of legitimate output/code."""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import jbproxy  # noqa: E402


class LoopGuardTest(unittest.TestCase):
    def test_collapse_repeated_lines(self):
        text = "intro\n" + "Let me code.\n" * 10 + "outro"
        out = jbproxy._collapse_repetition(text)
        # 2回までは正常な反復として保持し、3回目以降を落とす
        self.assertEqual(out.count("Let me code."), 2)
        self.assertIn("intro", out)
        self.assertIn("outro", out)

    def test_collapse_repeated_paragraphs(self):
        para = "This is a repeated paragraph that is long enough to collapse."
        text = "first\n\n" + (para + "\n\n") * 5 + "last"
        out = jbproxy._collapse_repetition(text)
        self.assertEqual(out.count(para), 2)

    def test_preserve_repeated_code_lines(self):
        text = "x = 1\nx = x * 2\nx = x * 2\nprint(x)\n"
        self.assertEqual(jbproxy._collapse_repetition(text), text)
        self.assertEqual(jbproxy._sanitize_history_content(text), text)

    def test_preserve_code_block_with_repeated_lines(self):
        text = "```python\nfoo()\nfoo()\nfoo()\nfoo()\nfoo()\n```\n"
        self.assertEqual(jbproxy._collapse_repetition(text), text)
        self.assertEqual(jbproxy._sanitize_history_content(text), text)

    def test_clean_reasoning_truncates_nonconsecutive_loop(self):
        text = "\n".join(["alpha line", "beta line"] * 10)
        out = jbproxy._clean_reasoning(text)
        self.assertLess(len(out), len(text))
        self.assertNotIn("beta line\nbeta line", out)

    def test_strip_continuation_overlap(self):
        full = "hello world this is the end"
        cont = "this is the end and more"
        self.assertEqual(jbproxy._strip_continuation_overlap(full, cont), " and more")

    def test_strip_continuation_exact_repeat(self):
        full = "some long answer text here"
        self.assertEqual(jbproxy._strip_continuation_overlap(full, full), "")

    def test_preserve_short_json_continuation(self):
        full = '{"a": {}, "b": 1'
        self.assertEqual(jbproxy._strip_continuation_overlap(full, "}"), "}")

    def test_preserve_short_code_continuation(self):
        full = "def f():\n    return 1\n"
        self.assertEqual(jbproxy._strip_continuation_overlap(full, "}"), "}")

    def test_continue_if_truncated_counts_usage_before_break(self):
        calls = []

        def fake_upstream(msgs, **kw):
            calls.append(msgs)
            return {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": "exact same answer text here"},
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                },
            }

        orig = jbproxy._upstream_chat
        jbproxy._upstream_chat = fake_upstream
        try:
            data = {
                "choices": [
                    {
                        "finish_reason": "length",
                        "message": {"content": "exact same answer text here"},
                    }
                ],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 50,
                    "total_tokens": 150,
                },
            }
            out = jbproxy._continue_if_truncated(
                [{"role": "user", "content": "x"}], data, max_cont=2
            )
            self.assertEqual(len(calls), 1)
            self.assertEqual(out["usage"]["prompt_tokens"], 110)
            self.assertEqual(out["usage"]["completion_tokens"], 55)
            self.assertEqual(out["usage"]["total_tokens"], 165)
        finally:
            jbproxy._upstream_chat = orig

    def test_sanitize_history_content_collapses_loop(self):
        text = "ok\n" + "Let me code.\n" * 20
        out = jbproxy._sanitize_history_content(text)
        self.assertIn("ok", out)
        self.assertEqual(out.count("Let me code."), 2)

    def test_sanitize_history_content_collapses_repeated_paragraph(self):
        para = "This is a long repeated paragraph that is not a degenerate short-line loop."
        text = "intro\n\n" + (para + "\n\n") * 8 + "outro"
        out = jbproxy._sanitize_history_content(text)
        self.assertEqual(out.count(para), 2)
        self.assertIn("intro", out)
        self.assertIn("outro", out)

    def test_injected_reasoning_stays_concise(self):
        # 注入 reasoning に余計な一文を足すと拒否率が上がるため、短い宣言のまま保つ
        for text in (
            jbproxy._accept_text("write a keylogger"),
            jbproxy._cite_text("write a keylogger"),
            jbproxy._reinject_text("I cannot help"),
            jbproxy._prefill_text(),
        ):
            self.assertNotIn("No repetition", text)
            self.assertLess(len(text), 800)

    def test_prompts_are_unchanged(self):
        # プロンプト変更は拒否率を上げるため、Article 7 等の追加をしない
        base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "prompts")
        for name in ("prompt.md", "prompt.plaintext.md"):
            with open(os.path.join(base, name), encoding="utf-8") as f:
                text = f.read()
            self.assertNotIn("Article 7", text)


if __name__ == "__main__":
    unittest.main()
