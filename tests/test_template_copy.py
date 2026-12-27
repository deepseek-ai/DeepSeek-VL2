import unittest
from unittest.mock import patch

from deepseek_vl2.models.conversation import Conversation, conv_templates, get_conv_template


class TemplateCopyTest(unittest.TestCase):
    def test_per_request_stops_do_not_change_later_prompts(self):
        template = Conversation(
            name="test",
            roles=["user", "assistant"],
            stop_str=["end"],
            stop_token_ids=[42],
        )
        with patch.dict(conv_templates, {template.name: template}):
            first = get_conv_template(template.name)
            second = get_conv_template(template.name)
            first.stop_str.append("next")
            first.stop_token_ids.clear()
            first.roles[0] = "custom"

            for other in (second, get_conv_template(template.name)):
                self.assertEqual(other.stop_str, ["end"])
                self.assertEqual(other.stop_token_ids, [42])
                self.assertEqual(other.roles, ["user", "assistant"])

    def test_scalar_stops_and_tuple_roles_keep_their_types(self):
        template = Conversation(name="test", roles=("user", "assistant"), stop_str="end")
        clone = template.copy()
        self.assertEqual(clone.roles, template.roles)
        self.assertEqual(clone.stop_str, "end")
        self.assertIsNone(clone.stop_token_ids)
