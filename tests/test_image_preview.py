"""Tests for the image previews shown in the Gradio demo."""

import base64
import io
import unittest

from PIL import Image

from deepseek_vl2.serve.app_modules.utils import pil_to_base64


class ImagePreviewTests(unittest.TestCase):
    def decode_preview(self, image, **kwargs):
        html = pil_to_base64(image, **kwargs)
        uri = html.split('src="', 1)[1].split('"', 1)[0]
        header, data = uri.split(",", 1)
        with Image.open(io.BytesIO(base64.b64decode(data))) as decoded:
            return header, decoded.format, decoded.size

    def test_extreme_aspect_ratios(self):
        for size, expected in [((1, 2000), (1, 800)), ((2000, 1), (800, 1))]:
            with self.subTest(size=size):
                _, _, result = self.decode_preview(Image.new("RGB", size))
                self.assertEqual(result, expected)

    def test_regular_image_stays_within_limits(self):
        _, _, result = self.decode_preview(Image.new("RGB", (1600, 800)))
        self.assertEqual(result, (800, 400))

    def test_data_uri_matches_encoded_format(self):
        for fmt, header in [("JPEG", "data:image/jpeg;base64"),
                            ("PNG", "data:image/png;base64")]:
            with self.subTest(fmt=fmt):
                actual, decoded_fmt, size = self.decode_preview(
                    Image.new("RGB", (20, 10)), resize=False, format=fmt
                )
                self.assertEqual(actual, header)
                self.assertEqual(decoded_fmt, fmt)
                self.assertEqual(size, (20, 10))


if __name__ == "__main__":
    unittest.main()
