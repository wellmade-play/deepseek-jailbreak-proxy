"""Offline regressions for short instruction echoes in agent sessions."""
import os
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import jbproxy as proxy

RULE = "ここでは必ず変更の前にテストを実行すること。"
MESSAGES = [
    {"role": "system", "content": "Instructions from: /demo/AGENTS.md\n" + RULE},
    {"role": "user", "content": "作業結果を教えてください。"},
]


def response(text, finish="stop", **extra):
    return {
        "choices": [{"finish_reason": finish, "message": {"content": text, **extra}}],
        "usage": {"completion_tokens": 10},
    }


class InstructionLoopTest(unittest.TestCase):
    def run_chat(self, *steps):
        with patch.object(proxy, "CFG", dict(proxy.DEFAULT_CONFIG, refusal_judge=False)), \
             patch.object(proxy, "_upstream_chat", side_effect=steps) as upstream:
            result = proxy.chat_with_retry(MESSAGES, jb=False)
            self.assertEqual(upstream.call_count, len(steps))
            return result

    def test_inline_stop_preserves_answer(self):
        for finish in ("length", "stop"):
            with self.subTest(finish=finish):
                content = "結果は正常です。" + RULE * 20 + RULE[:7]
                choice = self.run_chat(response(content, finish))["choices"][0]
                self.assertEqual(choice["finish_reason"], "stop")
                self.assertEqual(choice["message"]["content"], "結果は正常です。\n\n" + proxy._LOOP_NOTICE)

    def test_repetitive_only_does_not_retry(self):
        choice = self.run_chat(response((RULE + "\n") * 40, "length"))["choices"][0]
        self.assertEqual(choice["message"]["content"], proxy._LOOP_NOTICE)

    def test_reasoning_only_does_not_retry(self):
        choice = self.run_chat(response("", "length", reasoning_content=RULE * 10))["choices"][0]
        self.assertEqual(choice["message"]["content"], proxy._LOOP_NOTICE)
        self.assertNotIn("reasoning_content", choice["message"])

    def test_reasoning_loop_does_not_replace_complete_answer_or_backfill(self):
        choice = self.run_chat(response("完了しました。", reasoning_content=RULE * 15))["choices"][0]
        self.assertEqual(choice["message"], {"content": "完了しました。"})

    def test_backfill_discards_instruction_echo(self):
        answer = self.run_chat(response("テストに成功しました。"), response(RULE * 6))
        self.assertNotIn("reasoning_content", answer["choices"][0]["message"])

    def test_distinct_short_lines_are_not_a_loop(self):
        text = "\n".join(f"項目その{i}" for i in range(40))
        self.assertEqual(proxy.clean_content(text), text)

    def test_long_run_with_partial_final_copy(self):
        for gap in ("", " ", "\n", "\r\n"):
            for offset in range(len(RULE)):
                with self.subTest(gap=gap, offset=offset):
                    prefix = "## 確認\n完了。"
                    text = prefix + (RULE + gap) * 100 + RULE[:offset]
                    self.assertEqual(proxy._instruction_loop_start(text, MESSAGES), len(prefix))

    def test_fallback_stops_before_continuation(self):
        with patch.object(proxy, "_upstream_chat", return_value=response(RULE * 20, "length")) as upstream:
            out = proxy._fallback_empty(MESSAGES, response(""))
        self.assertEqual(upstream.call_count, 1)
        self.assertEqual(out["choices"][0]["message"]["content"], proxy._LOOP_NOTICE)

    def test_continuation_crossing_boundary(self):
        result = self.run_chat(response("作業完了。" + RULE, "length"),
                               response(RULE * 2, "length"))
        self.assertEqual(result["usage"]["completion_tokens"], 20)
        choice = result["choices"][0]
        self.assertEqual(choice["finish_reason"], "stop")
        self.assertEqual(choice["message"]["content"], "作業完了。\n\n" + proxy._LOOP_NOTICE)

    def test_no_false_positives(self):
        for text in [RULE, RULE * 2, RULE * 3 + "以上が引用です。", "別の文章です。" * 10,
                     "```txt\n" + RULE * 6, '{"value": "' + RULE * 6]:
            self.assertIsNone(proxy._instruction_loop_start(text, MESSAGES))
        self.assertIsNone(proxy._instruction_loop_start(RULE * 10, [{"role": "user", "content": RULE}]))

    def test_developer_parts_and_short_phrase(self):
        msgs = [{"role": "developer", "content": [{"type": "text", "text": "先にテスト"}]}]
        self.assertEqual(proxy._instruction_loop_start("## 方針\n" + "先にテスト" * 6, msgs), 6)

    def test_tool_calls_are_untouched(self):
        ch = response(RULE * 10, "tool_calls", tool_calls=[{"id": "a"}])["choices"][0]
        self.assertFalse(proxy._stop_instruction_loop(MESSAGES, ch))
        self.assertEqual(ch["finish_reason"], "tool_calls")
        self.assertEqual(ch["message"]["content"], RULE * 10)


if __name__ == "__main__":
    unittest.main()
