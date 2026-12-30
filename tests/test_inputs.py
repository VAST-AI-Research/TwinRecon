"""Input limits, ordering, and path safety independent of model weights."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

from PIL import Image
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from twinrecon import prepare_rgba_image
from twinrecon.cli import main
from twinrecon.config import InferenceConfig
from twinrecon.io import discover_cases, load_input_images


class InputTests(unittest.TestCase):
    def test_variable_views_and_natural_order(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for count in range(2, 7):
                images = root / str(count) / "images"
                images.mkdir(parents=True)
                for i in reversed(range(count)):
                    (images / f"view_{i}.png").touch()
            cases = discover_cases(root)
            self.assertEqual([len(paths) for _, paths in cases], [2, 3, 4, 5, 6])
            self.assertEqual(cases[-1][1][0].name, "view_0.png")

    def test_flat_named_groups_keep_numeric_view_order(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, count in [("plant_b", 6), ("figurine", 4), ("plant_a", 2)]:
                for index in reversed(range(1, count + 1)):
                    (root / f"{name}_{index}.png").touch()
            cases = discover_cases(root)
            self.assertEqual([case.name for case, _ in cases], ["figurine", "plant_a", "plant_b"])
            self.assertEqual([len(paths) for _, paths in cases], [4, 2, 6])
            self.assertEqual([p.name for p in cases[-1][1]],
                             [f"plant_b_{index}.png" for index in range(1, 7)])

    def test_flat_view_numbers_must_be_unique_and_consecutive(self):
        for names in (["object_1.png", "object_3.png"],
                      ["object_01.png", "object_1.png"],
                      ["object_1.png", "other.png"]):
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                for name in names:
                    (root / name).touch()
                with self.assertRaises(ValueError):
                    discover_cases(root)

    def test_reject_unsupported_views(self):
        for count in [1, 7]:
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "images").mkdir()
                for i in range(count):
                    (root / "images" / f"{i}.png").touch()
                with self.assertRaises(ValueError):
                    discover_cases(root)

    def test_reject_duplicate_or_escaping_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("duplicate", "escape"):
                images = root / name / "images"
                images.mkdir(parents=True)
                (images / "a.png").touch()
                target = images / "a.png" if name == "duplicate" else root / "outside.png"
                target.touch(exist_ok=True)
                (images / "b.png").symlink_to(target)
                with self.subTest(name=name), self.assertRaises(ValueError):
                    discover_cases(root / name)

    def test_cli_selects_one_flat_group_without_loading_models(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = Image.new("RGBA", (8, 8))
            image.putpixel((2, 2), (20, 30, 40, 255))
            for name in ("figurine", "plant_a"):
                for index in range(1, 5):
                    image.save(root / f"{name}_{index}.png")
            with patch("twinrecon.pipeline.TwinReconPipeline.from_pretrained") as load:
                with redirect_stdout(StringIO()) as output:
                    main(["--input", str(root), "--case", "figurine", "--validate-inputs"])
                self.assertEqual(json.loads(output.getvalue()),
                                 {"figurine": [f"figurine_{i}.png" for i in range(1, 5)]})
                load.assert_not_called()
                with self.assertRaisesRegex(ValueError, "No image group"):
                    main(["--input", str(root), "--case", "missing", "--validate-inputs"])

    def test_cfg_defaults_and_invalid_settings(self):
        self.assertEqual(InferenceConfig().geometry_cfg, 9.0)
        for invalid in [-1., float("nan"), float("inf")]:
            with self.assertRaises(ValueError):
                InferenceConfig(geometry_cfg=invalid)

    def test_square_segmented_inputs_allow_soft_edges_and_different_sizes(self):
        inputs = []
        for size in (8, 12):
            image = Image.new('RGBA', (size, size))
            image.putpixel((2, 2), (20, 30, 40, 255))
            image.putpixel((2, 3), (20, 30, 40, 64))
            inputs.append(image)
        images, _, _ = load_input_images(inputs)
        self.assertEqual([image.size for image in images], [(8, 8), (12, 12)])
        self.assertEqual([image.tobytes() for image in images],
                         [image.tobytes() for image in inputs])

    def test_reject_rectangular_opaque_empty_or_unsegmented_inputs(self):
        valid = Image.new('RGBA', (8, 8))
        valid.putpixel((2, 2), (20, 30, 40, 255))
        rectangular = valid.crop((0, 0, 8, 6))
        invalid = [
            (rectangular, 'Square image required'),
            (Image.new('RGBA', (8, 8), (20, 30, 40, 255)), 'transparent background'),
            (Image.new('RGBA', (8, 8), (20, 30, 40, 64)), 'transparent background'),
            (Image.new('RGBA', (8, 8)), 'no foreground'),
            (Image.new('RGB', (8, 8)), 'RGBA image required'),
        ]
        for image, message in invalid:
            with self.subTest(mode=image.mode, size=image.size, reason=message):
                with self.assertRaisesRegex(ValueError, message):
                    load_input_images([valid, image])

    def test_cli_checks_all_cases_before_loading_models(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ('a_valid', 'b_invalid'):
                images = root / name / 'images'
                images.mkdir(parents=True)
                image = Image.new('RGBA', (8, 8))
                image.putpixel((2, 2), (20, 30, 40, 255))
                if name == 'b_invalid':
                    image = image.crop((0, 0, 8, 6))
                for index in range(2):
                    image.save(images / f'{index}.png')
            for flags in ([], ['--validate-inputs']):
                with self.subTest(flags=flags), patch('twinrecon.pipeline.TwinReconPipeline.from_pretrained') as load:
                    with self.assertRaisesRegex(ValueError, 'Square image required'):
                        main(['--input', str(root), '--output', str(root / 'output'), *flags])
                    load.assert_not_called()
                    self.assertFalse((root / 'output').exists())
            valid_case = root / 'a_valid'
            with patch('twinrecon.pipeline.TwinReconPipeline.from_pretrained') as load, redirect_stdout(StringIO()) as output:
                main(['--input', str(valid_case), '--validate-inputs'])
                self.assertEqual(json.loads(output.getvalue()),
                                 {'a_valid': ['images/0.png', 'images/1.png']})
                load.assert_not_called()

    def test_prepare_rectangular_cutout_preserves_pixels_and_coordinates(self):
        image = Image.new('RGBA', (10, 6))
        for y in range(1, 5):
            for x in range(3, 6):
                image.putpixel((x, y), (x * 10, y * 20, 30, 64 if x == 3 else 255))
        original = image.tobytes()
        prepared, transform = prepare_rgba_image(image)
        self.assertEqual(prepared.size, (5, 5))
        self.assertEqual(transform['crop_box_xyxy'], [3, 1, 6, 5])
        self.assertEqual(transform['pad_left_top'], [1, 0])
        self.assertFalse(transform['resized'])
        affine = np.asarray(transform['original_to_prepared'])
        for y in range(1, 5):
            for x in range(3, 6):
                px, py, _ = affine @ [x, y, 1]
                self.assertEqual(prepared.getpixel((int(px), int(py))), image.getpixel((x, y)))
        self.assertEqual(prepared.getchannel('A').getextrema(), (0, 255))
        self.assertEqual(image.tobytes(), original)
        load_input_images([prepared, prepared])
        point = np.array([4, 3, 1])
        np.testing.assert_allclose(np.linalg.inv(affine) @ affine @ point, point)

    def test_prepare_square_cutout_is_unchanged_and_accepts_paths(self):
        image = Image.new('RGBA', (8, 8))
        image.putpixel((2, 3), (20, 30, 40, 255))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'cutout.png'
            image.save(path)
            for item in (image, path):
                prepared, transform = prepare_rgba_image(item)
                self.assertEqual(prepared.tobytes(), image.tobytes())
                self.assertIsNot(prepared, image)
                np.testing.assert_array_equal(transform['original_to_prepared'], np.eye(3))

    def test_preparation_requires_segmentation_and_valid_padding(self):
        for image in (Image.new('RGB', (8, 6)), Image.new('RGBA', (8, 6)),
                      Image.new('RGBA', (8, 6), (20, 30, 40, 255))):
            with self.assertRaises(ValueError):
                prepare_rgba_image(image)
        for ratio in (0, 1, -0.1, float('nan')):
            with self.assertRaises(ValueError):
                prepare_rgba_image(Image.new('RGBA', (8, 6)), padding_ratio=ratio)


if __name__ == "__main__":
    unittest.main()
