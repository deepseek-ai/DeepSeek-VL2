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

    def test_default_jpeg_accepts_transparency_and_palette(self):
        images = [Image.new("RGBA", (20, 10), (255, 0, 0, 0)),
                  Image.new("LA", (20, 10), (50, 0)),
                  Image.new("P", (20, 10))]
        palette = Image.new("P", (20, 10))
        palette.info["transparency"] = 0
        images.append(palette)
        for image in images:
            with self.subTest(mode=image.mode):
                mode = image.mode
                actual, decoded_fmt, size = self.decode_preview(image, resize=False)
                self.assertEqual((actual, decoded_fmt, size),
                                 ("data:image/jpeg;base64", "JPEG", (20, 10)))
                self.assertEqual(image.mode, mode)

    def test_jpeg_composites_transparency_on_white(self):
        image = Image.new("RGBA", (20, 10), (255, 0, 0, 0))
        preview = pil_to_base64(image, resize=False)
        data = preview.split("base64,", 1)[1].split('"', 1)[0]
        with Image.open(io.BytesIO(base64.b64decode(data))) as decoded:
            self.assertTrue(all(channel >= 248 for channel in decoded.getpixel((0, 0))))
        self.assertEqual(image.getpixel((0, 0)), (255, 0, 0, 0))

    def test_transparent_png_still_keeps_alpha(self):
        image = Image.new("RGBA", (20, 10), (255, 0, 0, 0))
        preview = pil_to_base64(image, format="PNG", resize=False)
        data = preview.split("base64,", 1)[1].split('"', 1)[0]
        with Image.open(io.BytesIO(base64.b64decode(data))) as decoded:
            self.assertEqual(decoded.mode, "RGBA")
            self.assertEqual(decoded.getpixel((0, 0)), (255, 0, 0, 0))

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
