"""Check camera invariants independently of the external model and GPU."""
import unittest
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
from twinrecon.refinement.geometry import FLIP, GRID, Q, YUP, coordinate_plan, transform


class RefinementGeometryTest(unittest.TestCase):
    def test_frame_roundtrip_and_calibrated_projection(self):
        rng = np.random.default_rng(17)
        points = rng.uniform(-.7, .7, (80, 3))
        for count in (2, 4, 6):
            es = []
            for angle in np.linspace(.31, 5.4, count):
                center = np.array([2.3 * np.sin(angle), .8, 2.3 * np.cos(angle)])
                forward = -center / np.linalg.norm(center)
                right = np.cross(forward, [0, 1, 0])
                right /= np.linalg.norm(right)
                down = np.cross(forward, right)
                rotation = np.stack([right, down, forward])
                es.append(np.c_[rotation, -rotation @ center])
            es = np.asarray(es)
            scales = []
            for frame in ("canonical", "first_view"):
                with self.subTest(count=count, frame=frame):
                    plan = coordinate_plan(points, es, frame)
                    scales.append(plan["scale"])
                    raw = transform(points, plan["source_to_raw"])
                    self.assertLessEqual(np.max(abs(raw)), .480001)
                    native = transform(raw, Q @ YUP)
                    restored = transform(native, plan["native_to_source"])
                    np.testing.assert_allclose(restored, points, atol=1e-12)
                    for e, c in zip(es, plan["c2ws"]):
                        original = points @ e[:, :3].T + e[:, 3]
                        raw_e = FLIP @ np.linalg.inv(plan["conditioning"] @ c) @ GRID
                        projected = transform(raw, raw_e)
                        np.testing.assert_allclose(projected[:, :2] / projected[:, 2:],
                            original[:, :2] / original[:, 2:], atol=1e-12)
            self.assertEqual(scales[0], scales[1])

    def test_invalid_frame_or_camera(self):
        points = np.eye(3)
        es = np.tile(np.c_[np.eye(3), [0, 0, 3]], (2, 1, 1))
        with self.assertRaises(ValueError):
            coordinate_plan(points, es, "unknown")
        es[0, 0, 0] = -1
        with self.assertRaises(ValueError):
            coordinate_plan(points, es, "canonical")

    def test_original_image_binding_and_pil_pixel_hashes(self):
        import trimesh
        from PIL import Image
        from twinrecon.io import digest
        from twinrecon.refinement.geometry import prepare
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prediction = root / "prediction"
            prediction.mkdir()
            trimesh.creation.box().export(prediction / "mesh.glb")
            e = np.tile(np.c_[np.eye(3), [0, 0, 3.]], (2, 1, 1))
            k = np.tile([[70., 0, 8], [0, 72., 8], [0, 0, 1]], (2, 1, 1))
            np.savez(prediction / "cameras.npz", extrinsics=e, intrinsics=k,
                     image_sizes_hw=np.full((2, 2), 16))
            images, records = [], []
            for i in range(2):
                image = Image.new("RGBA", (16, 16), (i * 30, 80, 120, 255))
                image.putpixel((0, 0), (0, 0, 0, 0))
                path = root / f"{i}.png"
                image.save(path)
                images.append(path)
                records.append(dict(sha256=hashlib.sha256(image.tobytes()).hexdigest(),
                                    sha256_scope="rgba_pixels") if i == 0 else dict(sha256=digest(path)))
            (prediction / "metadata.json").write_text(json.dumps(dict(input_images=records)))
            record = prepare(prediction, images, root / "valid", "canonical")
            self.assertLess(max(record["projection_max_px"]), 1e-10)
            with self.assertRaisesRegex(ValueError, "same order"):
                prepare(prediction, list(reversed(images)), root / "invalid", "canonical")


if __name__ == "__main__":
    unittest.main()
