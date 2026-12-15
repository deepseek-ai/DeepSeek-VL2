import unittest
from types import SimpleNamespace

import torch

from deepseek_vl2.models.processing_deepseek_vl_v2 import DeepseekVLV2Processor


class TextOnlyInputs(unittest.TestCase):
    def setUp(self):
        processor = DeepseekVLV2Processor.__new__(DeepseekVLV2Processor)
        processor.tokenizer = SimpleNamespace(
            bos_token_id=1, eos_token_id=2, pad_token_id=0,
            encode=lambda text, add_special_tokens: [3] if text else [],
        )
        processor.image_size = 8
        processor.image_token = "<image>"
        processor.image_token_id = 4
        processor.ignore_id = -100
        processor.sft_format = "deepseek"
        processor.mask_prompt = True
        self.processor = processor

    def check_text_only(self, **kwargs):
        actual = self.processor(force_batchify=False, **kwargs)
        expected = self.processor(images=[], force_batchify=False, **kwargs)
        for key in ("input_ids", "target_ids", "images_seq_mask", "images", "images_spatial_crop"):
            self.assertTrue(torch.equal(actual[key], expected[key]), key)
        self.assertFalse(actual.images_seq_mask.any())
        self.assertEqual(actual.num_image_tokens, [])

    def test_prompt(self):
        self.check_text_only(prompt="Hello")

    def test_conversation(self):
        self.check_text_only(conversations=[
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": ""},
        ])

    def test_missing_image_still_rejected(self):
        with self.assertRaises(AssertionError):
            self.processor(prompt="<image>", images=[], force_batchify=False)
