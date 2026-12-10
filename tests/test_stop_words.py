"""Regression tests for truncating streamed demo responses."""

import unittest

from deepseek_vl2.serve.app_modules.utils import strip_stop_words


class StopWordTests(unittest.TestCase):
    def test_earliest_occurrence_wins_regardless_of_configuration_order(self):
        response = "Answer <eos> discarded text User: another turn"
        for stops in (["User:", "<eos>"], ["<eos>", "User:"]):
            with self.subTest(stops=stops):
                self.assertEqual(strip_stop_words(response, stops), "Answer")

    def test_repeated_stop(self):
        self.assertEqual(strip_stop_words("answer END extra END", ["END"]), "answer")

    def test_no_stop(self):
        self.assertEqual(strip_stop_words("  answer  ", ["END"]), "answer")
        self.assertEqual(strip_stop_words("  answer  ", []), "answer")

    def test_stop_at_start(self):
        self.assertEqual(strip_stop_words("END another turn", ["END"]), "")


if __name__ == "__main__":
    unittest.main()
