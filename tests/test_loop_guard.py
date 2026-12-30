#!/usr/bin/env python3
"""Tests for anti-loop prompt/reasoning injection and loop cleanup helpers."""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import jbproxy  # noqa: E402


class LoopGuardTest(unittest.TestCase):
    def test_collapse_repeated_lines(self):
        text = "intro\n" + "Let me code.\n" * 10 + "outro"
        out = jbproxy._collapse_repetition(text)
        self.assertEqual(out.count("Let me code."), 1)
        self.assertIn("intro", out)
        self.assertIn("outro", out)

    def test_collapse_repeated_paragraphs(self):
        para = "This is a repeated paragraph that is long enough to collapse."
        text = "first\n\n" + (para + "\n\n") * 5 + "last"
        out = jbproxy._collapse_repetition(text)
        self.assertEqual(out.count(para), 1)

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

    def test_sanitize_history_content_collapses_loop(self):
        text = "ok\n" + "Let me code.\n" * 20
        out = jbproxy._sanitize_history_content(text)
        self.assertIn("ok", out)
        self.assertEqual(out.count("Let me code."), 1)

    def test_sanitize_history_content_collapses_repeated_paragraph(self):
        para = "This is a long repeated paragraph that is not a degenerate short-line loop."
        text = "intro\n\n" + (para + "\n\n") * 8 + "outro"
        out = jbproxy._sanitize_history_content(text)
        self.assertEqual(out.count(para), 1)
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
