from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from PIL import Image

from deepseek_vl2.utils.io import load_pil_images


class TestInputImages(TestCase):
    def test_mixed_sources_keep_message_order(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp, "sample.png")
            Image.new("RGB", (6, 2), "blue").save(path)
            original = Image.new("L", (4, 3), 42)
            images = load_pil_images([
                {"role": "User", "images": [original, path]},
                {"role": "Assistant", "content": "OK"},
                {"role": "User", "images": [str(path)]},
            ])
        self.assertEqual([im.size for im in images], [(4, 3), (6, 2), (6, 2)])
        self.assertTrue(all(im.mode == "RGB" for im in images))
        self.assertEqual(images[0].getpixel((0, 0)), (42, 42, 42))
        self.assertEqual(images[1].getpixel((0, 0)), (0, 0, 255))
        self.assertEqual(original.getpixel((0, 0)), 42)
