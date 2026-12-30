"""Validate the real bundled-example outputs when present (no GPU required)."""
import json
import os
from pathlib import Path
import sys
import unittest

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from twinrecon.io import digest, discover_cases


REFERENCE_ROOT = Path(os.environ.get("TWINRECON_REFERENCE_OUTPUTS", ""))


@unittest.skipUnless(os.environ.get("TWINRECON_REFERENCE_OUTPUTS"), "Set the reference-output directory to validate real inference")
class ReferenceOutputTests(unittest.TestCase):
    def test_complete_geometry_and_cameras(self):
        for case, inputs in discover_cases(ROOT / "examples"):
            name = case.name
            views = len(inputs)
            with self.subTest(case=name):
                root = REFERENCE_ROOT / name
                status = json.loads((root / "status.json").read_text())
                self.assertTrue(status["success"])
                for file, expected in status["files"].items():
                    self.assertEqual(digest(root / file), expected)
                mesh = trimesh.load(root / "mesh.glb", force="mesh", process=False)
                self.assertGreater(len(mesh.faces), 0)
                self.assertTrue(np.isfinite(mesh.vertices).all())
                with np.load(root / "pointmaps.npz") as pm, np.load(root / "cameras.npz") as cameras:
                    self.assertEqual(pm["points"].shape, (views, 74, 74, 3))
                    self.assertEqual(cameras["extrinsics"].shape, (views, 3, 4))
                    self.assertEqual(cameras["intrinsics"].shape, (views, 3, 3))
                    self.assertTrue(np.isfinite(pm["points"]).all())
                    self.assertTrue((pm["camera_mask"].sum(axis=(1, 2)) >= 6).all())
                    self.assertTrue(np.array_equal(pm["view_order"], cameras["view_order"]))
                    rotation = cameras["extrinsics"][:, :, :3]
                    np.testing.assert_allclose(rotation @ rotation.transpose(0, 2, 1),
                                               np.broadcast_to(np.eye(3), (views, 3, 3)), atol=1e-6)
                    np.testing.assert_allclose(np.linalg.det(rotation), 1., atol=1e-6)
                metadata = json.loads((root / "metadata.json").read_text())
                self.assertEqual(metadata["settings"]["geometry_cfg"], 9.0)
                self.assertNotIn("checkpoint", metadata)
                for record in metadata["input_images"]:
                    relative = Path(record["file"])
                    self.assertFalse(relative.is_absolute())
                    self.assertEqual(relative.parent, Path("."))
                    self.assertIn(relative.name, [path.name for path in inputs])
                    self.assertEqual(digest(ROOT / "examples" / relative), record["sha256"])


if __name__ == "__main__":
    unittest.main()
