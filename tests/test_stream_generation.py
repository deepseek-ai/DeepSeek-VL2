"""Regression tests for generation-thread failures without model weights."""

import unittest

from transformers import TextIteratorStreamer

from deepseek_vl2.serve.streaming import stream_generation


class GenerationStreamingTests(unittest.TestCase):
    def stream(self, generate):
        # A timeout keeps a regression from hanging the test suite forever.
        streamer = TextIteratorStreamer(None, skip_prompt=True, timeout=1)
        return stream_generation(generate, {"streamer": streamer}, streamer)

    def test_successful_generation_preserves_text(self):
        def generate(streamer):
            streamer.on_finalized_text("first ")
            streamer.on_finalized_text("second", stream_end=True)

        self.assertEqual(list(self.stream(generate)), ["first ", "second"])

    def test_failure_before_first_chunk_raises_original_error(self):
        failure = RuntimeError("generation failed")

        def generate(streamer):
            raise failure

        with self.assertRaises(RuntimeError) as caught:
            list(self.stream(generate))
        self.assertIs(caught.exception, failure)

    def test_failure_after_partial_output_raises_original_error(self):
        failure = ValueError("generation failed after output")

        def generate(streamer):
            streamer.on_finalized_text("partial ")
            raise failure

        chunks = self.stream(generate)
        self.assertEqual(next(chunks), "partial ")
        with self.assertRaises(ValueError) as caught:
            list(chunks)
        self.assertIs(caught.exception, failure)

    def test_failure_after_stop_signal_is_not_reported_as_success(self):
        failure = RuntimeError("generation cleanup failed")

        def generate(streamer):
            streamer.on_finalized_text("complete", stream_end=True)
            raise failure

        chunks = self.stream(generate)
        self.assertEqual(next(chunks), "complete")
        with self.assertRaises(RuntimeError) as caught:
            list(chunks)
        self.assertIs(caught.exception, failure)


if __name__ == "__main__":
    unittest.main()
