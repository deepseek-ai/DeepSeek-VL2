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

    def test_exif_rotation_is_applied_once_for_files_and_memory(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp, "phone.jpg")
            photo = Image.new("RGB", (32, 16), "white")
            photo.paste("black", (0, 0, 16, 16))
            exif = photo.getexif()
            exif[274] = 6
            photo.save(path, exif=exif)
            with Image.open(path) as source:
                images = load_pil_images([{"role": "User", "images": [source, path]}])
                self.assertEqual(source.size, (32, 16))
                self.assertEqual(source.getexif()[274], 6)

        for image in images:
            self.assertEqual(image.size, (16, 32))
            self.assertNotIn(274, image.getexif())
            self.assertLess(max(image.getpixel((8, 6))), 10)
            self.assertGreater(min(image.getpixel((8, 26))), 245)
