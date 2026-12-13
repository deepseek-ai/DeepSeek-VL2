"""Offline regressions for the web demo's context/history boundary.

Load the actual source functions and conversation template without importing the
model, Gradio or CUDA. The tokenizer and model are deterministic test doubles;
these tests exercise history selection, not model inference or image-token cost.
"""
import ast
import contextlib
import importlib.util
import logging
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest


ROOT = Path(__file__).resolve().parents[1]
CONVERSATION_PATH = ROOT / "deepseek_vl2/models/conversation.py"
SPEC = importlib.util.spec_from_file_location("demo_test_conversation", CONVERSATION_PATH)
conversation_module = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = conversation_module
SPEC.loader.exec_module(conversation_module)


def load_functions(path, names, namespace):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    functions = [node for node in tree.body
                 if isinstance(node, ast.FunctionDef) and node.name in names]
    for node in functions:
        node.decorator_list = []  # isolate UI wrapper, not the function body
    assert {node.name for node in functions} == set(names)
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), namespace)


class CharacterTokenizer:
    def encode(self, text):
        return list(text)


class ContextHistoryTests(unittest.TestCase):
    def setUp(self):
        self.errors = []
        self.model_calls = []
        self.tokenizer = CharacterTokenizer()
        self.processor = SimpleNamespace(new_chat_template=self.new_conversation)
        self.namespace = {
            "SeparatorStyle": conversation_module.SeparatorStyle,
            "IMAGE_TOKEN": "<image>",
            "logger": logging.getLogger(__name__),
            "gr": SimpleNamespace(Error=self.errors.append),
            "torch": SimpleNamespace(
                tensor=lambda values: SimpleNamespace(size=lambda _: len(values)),
                no_grad=contextlib.nullcontext,
                cuda=SimpleNamespace(empty_cache=lambda: None),
            ),
            "fetch_model": lambda _: (self.tokenizer, object(), self.processor),
            "deepseek_generate": self.generate,
            "strip_stop_words": lambda text, _: text,
            "is_variable_assigned": lambda _: False,
            "args": SimpleNamespace(chunk_size=-1),
        }
        # The actual converter's annotation is resolved at definition time.
        self.namespace["Conversation"] = conversation_module.Conversation
        load_functions(ROOT / "deepseek_vl2/serve/inference.py",
                       {"convert_conversation_to_prompts"}, self.namespace)
        load_functions(ROOT / "web_demo.py", {
            "generate_prompt_with_history", "get_prompt", "predict",
            "to_gradio_chatbot", "to_gradio_history",
        }, self.namespace)
        self.roles = self.new_conversation().roles

    @staticmethod
    def new_conversation():
        return conversation_module.get_conv_template("deepseek")

    def generate(self, **kwargs):
        self.model_calls.append(kwargs["conversations"])
        yield "answer"

    def prompt_size(self, history, text):
        conv = self.new_conversation()
        conv.messages = [list(message) for message in history]
        conv.append_message(self.roles[0], text)
        conv.append_message(self.roles[1], "")
        return len(self.tokenizer.encode(self.namespace["get_prompt"](conv).replace("</s>", "")))

    def predict(self, text, history, max_length):
        chatbot = [[history[i][1], history[i + 1][1]] for i in range(0, len(history) - 1, 2)]
        return list(self.namespace["predict"](
            text, [], chatbot, history, 0.9, 0.1, 1.0, 16, max_length, "test-model"
        ))

    def test_predict_trims_model_context_but_keeps_display_and_caller_history(self):
        history = [[self.roles[0], "old " * 60], [self.roles[1], "previous"]]
        original = [message[:] for message in history]
        result = self.predict("new", history, self.prompt_size([], "new"))
        self.assertEqual([m["content"] for m in self.model_calls[0]], ["new", ""])
        self.assertEqual(history, original)
        self.assertEqual(result[-1][1], original + [[self.roles[0], "new"], [self.roles[1], "answer"]])

    def test_exact_limit_keeps_previous_turn(self):
        history = [[self.roles[0], "old"], [self.roles[1], "previous"]]
        original = [message[:] for message in history]
        self.predict("new", history, self.prompt_size(history, "new"))
        self.assertEqual([m["content"] for m in self.model_calls[0]], ["old", "previous", "new", ""])
        self.assertEqual(history, original)

    def test_oversized_current_turn_returns_status_without_generating(self):
        history = [[self.roles[0], "old"], [self.roles[1], "previous"]]
        original = [message[:] for message in history]
        result = self.predict("too long", history, 1)
        self.assertEqual(self.model_calls, [])
        self.assertEqual(history, original)
        self.assertEqual(result[-1][1], original)
        self.assertNotEqual(result[-1][2], "Generate: Success")

    def test_unpaired_history_is_rejected_before_generation(self):
        history = [[self.roles[0], "orphan"]]
        original = [message[:] for message in history]
        result = self.predict("new", history, 10000)
        self.assertEqual(self.model_calls, [])
        self.assertEqual(history, original)
        self.assertNotEqual(result[-1][2], "Generate: Success")

    def test_trimmed_image_turn_remains_in_display_only(self):
        # Image contents are opaque to this selection logic, so use a sentinel.
        image = object()
        history = [[self.roles[0], ("<image> old", [image])], [self.roles[1], "previous"]]
        original = [message[:] for message in history]
        model, display = self.namespace["generate_prompt_with_history"](
            "new", [], history, self.processor, self.tokenizer, self.prompt_size([], "new")
        )
        self.assertEqual(model.messages, [[self.roles[0], "new"], [self.roles[1], ""]])
        self.assertIs(display.messages[0][1][1][0], image)
        self.assertEqual(history, original)
        display.update_last_message("answer")
        self.assertEqual(model.messages[-1][1], "")


if __name__ == "__main__":
    unittest.main()
