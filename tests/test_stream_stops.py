import unittest
from unittest.mock import MagicMock, patch

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import LlamaTokenizerFast

from deepseek_vl2.serve import inference


class StreamStopsTest(unittest.TestCase):
    def test_stop_matches_generated_suffix_without_bos(self):
        vocab = {word: i for i, word in enumerate(['<unk>', '<s>', '</s>', 'answer', 'User', ':'])}
        backend = Tokenizer(WordLevel(vocab, unk_token='<unk>'))
        backend.pre_tokenizer = WhitespaceSplit()
        tokenizer = LlamaTokenizerFast(tokenizer_object=backend, add_bos_token=True)
        inputs = MagicMock(input_ids=torch.tensor([[1, 3]]))

        with patch.object(inference, 'Thread') as thread, patch.object(inference, 'TextIteratorStreamer', return_value=[]):
            list(inference.generate(MagicMock(), tokenizer, inputs, stop_words=['User :', '</s>', '']))

        criteria = thread.call_args.kwargs['kwargs']['stopping_criteria']
        self.assertFalse(criteria(torch.tensor([[1, 3]]), None))
        self.assertFalse(criteria(torch.tensor([[1, 3, 4]]), None))
        self.assertTrue(criteria(torch.tensor([[1, 3, 4, 5]]), None))
        self.assertTrue(criteria(torch.tensor([[1, 3, 2]]), None))
