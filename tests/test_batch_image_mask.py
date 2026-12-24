import unittest

import torch
from PIL import Image
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import LlamaTokenizerFast

from deepseek_vl2.models import DeepseekVLV2Processor


class ImageMaskTest(unittest.TestCase):
    def test_padding_can_share_the_eos_id(self):
        tokens = ['a', 'b', '<s>', '</s>', '<image>', '<unk>']
        vocab = {token: i for i, token in enumerate(tokens)}
        tokenizer = LlamaTokenizerFast(
            tokenizer_object=Tokenizer(WordLevel(vocab, unk_token='<unk>')),
            pad_token='</s>',
            add_bos_token=False,
        )
        processor = DeepseekVLV2Processor(
            tokenizer=tokenizer,
            candidate_resolutions=((32, 32),),
            patch_size=16,
            downsample_ratio=1,
        )
        image = Image.new('RGB', (32, 32))
        samples = [
            processor(prompt='<image>' * n, images=[image] * n,
                      inference_mode=False, force_batchify=False)
            for n in (1, 2)
        ]
        self.assertEqual(processor.pad_id, processor.eos_id)
        for side in ('left', 'right'):
            with self.subTest(side=side):
                batch = processor.batchify(samples, padding=side)
                for i, sample in enumerate(samples):
                    mask = batch.attention_mask[i]
                    self.assertEqual(mask.sum().item(), len(sample))
                    self.assertTrue(torch.equal(batch.labels[i][mask], sample.target_ids))
                    self.assertTrue((batch.labels[i][~mask] == processor.ignore_id).all())
                    self.assertEqual(batch.labels[i][mask][-1].item(), processor.eos_id)

    def test_padding_preserves_boolean_image_positions(self):
        image = Image.new('RGB', (32, 32))
        for pad_id in (0, 1, 5):
            tokens = ['a', 'b', '<s>', '</s>', '<image>', 'c', '<unk>']
            tokens[pad_id] = '<pad>'
            vocab = {token: i for i, token in enumerate(tokens)}
            tokenizer = LlamaTokenizerFast(
                tokenizer_object=Tokenizer(WordLevel(vocab, unk_token='<unk>')),
                pad_token='<pad>',
                add_bos_token=False,
            )
            processor = DeepseekVLV2Processor(
                tokenizer=tokenizer,
                candidate_resolutions=((32, 32),),
                patch_size=16,
                downsample_ratio=1,
                pad_token='<pad>',
            )
            samples = [
                processor(prompt='<image>' * n, images=[image] * n, force_batchify=False)
                for n in (1, 2)
            ]
            for side in ('left', 'right'):
                with self.subTest(pad_id=pad_id, side=side):
                    batch = processor.batchify(samples, padding=side)
                    mask = batch.images_seq_mask
                    self.assertEqual(mask.dtype, torch.bool)
                    self.assertTrue(torch.equal(mask, batch.input_ids == processor.image_token_id))
                    self.assertFalse(mask[~batch.attention_mask].any())
