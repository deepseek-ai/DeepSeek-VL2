"""Regression tests for prompt formatting without loading model weights."""

import runpy
import unittest
from pathlib import Path

# The conversation module has no ML dependencies; importing the models package
# would load torch and transformers.
conversation = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "deepseek_vl2/models/conversation.py")
)
get_conv_template = conversation["get_conv_template"]


class DeepSeekV2PromptTests(unittest.TestCase):
    def test_registered_roles(self):
        conv = get_conv_template("deepseekv2")
        conv.append_message(conv.roles[0], "First question")
        conv.append_message(conv.roles[1], "First answer")
        conv.append_message(conv.roles[0], "Second question")
        conv.append_message(conv.roles[1], None)
        self.assertEqual(
            conv.get_prompt(),
            "<｜sft▁begin｜>\nFirst question\n<｜sft▁end｜>"
            "First answer<｜end▁of▁sentence｜>"
            "<｜sft▁begin｜>\nSecond question\n<｜sft▁end｜>",
        )

    def test_legacy_and_lowercase_user_roles(self):
        for user_role in ("User", "user"):
            with self.subTest(role=user_role):
                conv = get_conv_template("deepseekv2")
                conv.append_message(user_role, "Question")
                conv.append_message("Assistant", "Answer")
                self.assertEqual(
                    conv.get_prompt(),
                    "<｜sft▁begin｜>\nQuestion\n<｜sft▁end｜>"
                    "Answer<｜end▁of▁sentence｜>",
                )

    def test_default_template_unchanged(self):
        conv = get_conv_template("deepseek")
        conv.append_message(conv.roles[0], "Question")
        conv.append_message(conv.roles[1], None)
        self.assertEqual(
            conv.get_prompt(), "<|User|>: Question\n\n<|Assistant|>:"
        )


if __name__ == "__main__":
    unittest.main()
