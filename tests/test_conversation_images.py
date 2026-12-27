import unittest

from PIL import Image
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import LlamaTokenizerFast

from deepseek_vl2.models import DeepseekVLV2Processor


class ConversationImagesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        vocab = {name: i for i, name in enumerate(['<pad>', '<s>', '</s>', '<image>', '<unk>'])}
        tokenizer = LlamaTokenizerFast(
            tokenizer_object=Tokenizer(WordLevel(vocab, unk_token='<unk>')),
            pad_token='<pad>',
            add_bos_token=False,
        )
        cls.processor = DeepseekVLV2Processor(
            tokenizer=tokenizer, candidate_resolutions=((32, 32),),
            patch_size=16, downsample_ratio=1,
        )

    def test_unused_image_is_rejected_after_the_last_turn(self):
        image = Image.new('RGB', (32, 32))
        for content, images in [('hello', [image]), ('<image> describe', [image, image])]:
            messages = [{'role': 'user', 'content': content}, {'role': 'assistant', 'content': ''}]
            with self.subTest(content=content), self.assertRaisesRegex(ValueError, 'image'):
                self.processor(conversations=messages, images=images, force_batchify=False)

    def test_each_turn_consumes_its_own_image(self):
        messages = [
            {'role': 'user', 'content': '<image> first'},
            {'role': 'assistant', 'content': 'red'},
            {'role': 'user', 'content': '<image> second'},
            {'role': 'assistant', 'content': ''},
        ]
        images = [Image.new('RGB', (32, 32), color) for color in ('red', 'blue')]
        sample = self.processor(conversations=messages, images=images, force_batchify=False)
        self.assertEqual(len(sample.num_image_tokens), 2)
        self.assertEqual(sample.images_seq_mask.sum().item(), sum(sample.num_image_tokens))
        self.assertGreater(sample.images[0, 0].mean(), sample.images[0, 2].mean())
        self.assertGreater(sample.images[-1, 2].mean(), sample.images[-1, 0].mean())
