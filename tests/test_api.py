"""Public input and export behavior, independent of model weights and CUDA."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch
import trimesh
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from twinrecon import InferenceConfig, ReconstructionResult
from twinrecon.config import load_model_config
from twinrecon.io import digest, load_input_images


class ApiTests(unittest.TestCase):
    def test_ordered_pil_and_path_inputs_are_not_mutated(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'first.png'
            source = Image.new('RGBA', (8, 8), (20, 30, 40, 255))
            source.putpixel((7, 7), (0, 0, 0, 0))
            source.save(path)
            other = Image.new('RGBA', (4, 4), (40, 30, 20, 255))
            other.putpixel((3, 3), (0, 0, 0, 0))
            images, names, records = load_input_images([other, path])
            self.assertEqual([im.size for im in images], [(4, 4), (8, 8)])
            self.assertEqual(records[0]['sha256_scope'], 'rgba_pixels')
            self.assertEqual(records[1]['sha256'], digest(path))
            images[0].putpixel((0, 0), (0, 0, 0, 0))
            self.assertEqual(other.getpixel((0, 0)), (40, 30, 20, 255))
            self.assertEqual(len(set(names)), 2)

    def test_invalid_images_fail_before_model_execution(self):
        rgba = Image.new('RGBA', (8, 8), (20, 30, 40, 255))
        rgba.putpixel((7, 7), (0, 0, 0, 0))
        for images in [[rgba], [rgba] * 7, [rgba, Image.new('RGB', (8, 8))]]:
            with self.assertRaises(ValueError):
                load_input_images(images)
        for images in [rgba, 'case/images', [rgba, object()]]:
            with self.assertRaises(TypeError):
                load_input_images(images)

    def test_packaged_model_metadata_matches_legacy_config(self):
        config = load_model_config()
        self.assertEqual(config, load_model_config(ROOT / 'configs/model.json'))
        self.assertNotIn('checkpoint', config)
        self.assertEqual(InferenceConfig().geometry_cfg, 9.0)

    @staticmethod
    def result(metadata=None):
        return ReconstructionResult(
            mesh=trimesh.creation.box(),
            pointmaps={'points': np.zeros((2, 3, 3, 3), dtype=np.float32),
                       'mask': np.ones((2, 3, 3), dtype=bool)},
            cameras={'extrinsics': np.zeros((2, 3, 4)), 'intrinsics': np.zeros((2, 3, 3))},
            metadata=metadata if metadata is not None else {'case_id': 'test'},
            trace=[{'step': 1}], latent=torch.arange(8, dtype=torch.float32))

    def test_result_roundtrip_and_refusal_preserve_success(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result = self.result()
            target = result.save(root / 'plain')
            self.assertFalse((target / 'latent.safetensors').exists())
            with np.load(target / 'pointmaps.npz') as data:
                np.testing.assert_array_equal(data['points'], result.pointmaps['points'])
            with np.load(target / 'cameras.npz') as data:
                np.testing.assert_array_equal(data['intrinsics'], result.cameras['intrinsics'])
            mesh = trimesh.load(target / 'mesh.glb', force='mesh', process=False)
            np.testing.assert_array_equal(mesh.faces, result.mesh.faces)
            status = (target / 'status.json').read_bytes()
            for name, sha in json.loads(status)['files'].items():
                self.assertEqual(digest(target / name), sha)
            with self.assertRaises(FileExistsError):
                result.save(target)
            self.assertEqual((target / 'status.json').read_bytes(), status)
            result.save(root / 'latent', save_latent=True)
            self.assertTrue(torch.equal(load_file(str(root / 'latent/latent.safetensors'))['latent'], result.latent))

    def test_export_failure_cannot_mark_success(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / 'failed'
            with self.assertRaises(ValueError):
                self.result({'invalid': float('nan')}).save(target)
            self.assertFalse(json.loads((target / 'status.json').read_text())['success'])


if __name__ == '__main__':
    unittest.main()
