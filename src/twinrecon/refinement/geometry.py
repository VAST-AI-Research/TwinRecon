"""Our camera/structure adapter; no Pixal3D models or source are bundled."""
from pathlib import Path
import json

import numpy as np
from PIL import Image

YUP = np.eye(4)
YUP[:3, :3] = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
GRID = np.linalg.inv(YUP)
FLIP = np.diag([1., -1., -1., 1.])
Q = np.array([[-1, 0, 0, 0], [0, 0, -1, 0], [0, -1, 0, 0], [0, 0, 0, 1.]])
# The released Twin decoder uses a nominal extent of 1.96 in model units.
# Preserve that unit conversion before applying the shared cube-fit scalar.
TWIN_NOMINAL_EXTENT = 1.96


def transform(points, matrix):
    return np.asarray(points) @ matrix[:3, :3].T + matrix[:3, 3]


def coordinate_plan(vertices, extrinsics, frame):
    """Fit both supported orientations with the same scalar, without GT."""
    if frame not in ("canonical", "first_view"):
        raise ValueError("Unknown conditioning frame")
    es = np.asarray(extrinsics, dtype=float)
    if es.ndim != 3 or es.shape[1:] != (3, 4) or not 2 <= len(es) <= 6:
        raise ValueError("Expected 2–6 OpenCV world-to-camera extrinsics")
    if not np.isfinite(es).all() or not np.isfinite(vertices).all():
        raise ValueError("Nonfinite geometry or cameras")
    if not np.allclose(es[:, :3, :3] @ es[:, :3, :3].transpose(0, 2, 1),
                       np.eye(3), atol=1e-5) or np.any(np.linalg.det(es[:, :3, :3]) < .999):
        raise ValueError("Camera rotations must be proper orthonormal matrices")
    homogeneous = np.tile(np.eye(4), (len(es), 1, 1))
    homogeneous[:, :3] = es
    c2ws = np.linalg.inv(YUP) @ np.linalg.inv(homogeneous) @ FLIP
    zup = transform(vertices, np.linalg.inv(YUP))
    front = GRID.copy()
    front[1, 3] = -np.linalg.norm(c2ws[0, :3, 3])
    first = np.linalg.inv(GRID) @ front @ np.linalg.inv(c2ws[0])
    extent = max(float(np.max(np.abs(transform(zup, first)))),
                 float(np.max(np.abs(transform(zup, np.linalg.inv(GRID))))))
    if not extent > 0:
        raise ValueError("Empty or degenerate structure")
    scale = min(1. / TWIN_NOMINAL_EXTENT, .48 / extent)
    c2ws[:, :3, 3] *= scale
    source_to_zup = np.linalg.inv(YUP).copy()
    source_to_zup[:3, :3] *= scale
    front[1, 3] = -np.linalg.norm(c2ws[0, :3, 3])
    conditioning = front @ np.linalg.inv(c2ws[0]) if frame == "first_view" else np.eye(4)
    world_to_raw = np.linalg.inv(GRID) @ conditioning
    source_to_raw = world_to_raw @ source_to_zup
    # Native vertex exporter applies YUP, then inference_mv applies Q.
    native_to_source = np.linalg.inv(source_to_raw) @ np.linalg.inv(Q @ YUP)
    return dict(scale=scale, c2ws=c2ws, conditioning=conditioning,
                source_to_raw=source_to_raw, native_to_source=native_to_source)


def prepare(prediction, images, work, frame):
    """Rectify calibrated RGBA images and transform the *full* input Mesh."""
    import cv2
    import trimesh
    prediction, work = Path(prediction), Path(work)
    views = work / "views"
    views.mkdir(parents=True)
    model = trimesh.load(prediction / "mesh.glb", force="mesh", process=False)
    if not len(model.faces):
        raise ValueError("The full Twin Mesh has no faces")
    with np.load(prediction / "cameras.npz", allow_pickle=False) as data:
        es, ks = data["extrinsics"].copy(), data["intrinsics"].copy()
        sizes = data["image_sizes_hw"].copy()
    if len(es) != len(images) or ks.shape != (len(images), 3, 3):
        raise ValueError("Input/camera count mismatch")
    # Where available, bind the image order to the original inference receipt.
    metadata_file = prediction / "metadata.json"
    if metadata_file.is_file():
        import hashlib
        from twinrecon.io import digest
        original = json.loads(metadata_file.read_text()).get("input_images")
        if original:
            actual = []
            for row, path in zip(original, images):
                if row.get("sha256_scope") == "rgba_pixels":
                    with Image.open(path) as image:
                        actual.append(hashlib.sha256(image.tobytes()).hexdigest())
                else:
                    actual.append(digest(path))
            if len(original) != len(images) or [row["sha256"] for row in original] != actual:
                raise ValueError("Use the exact original Twin input images, in the same order")
    plan = coordinate_plan(np.asarray(model.vertices), es, frame)
    raw = transform(model.vertices, plan["source_to_raw"])
    if np.max(np.abs(raw)) > .480001:
        raise ValueError("Structure does not fit the native conditioning cube")
    sampled = np.asarray(model.vertices)[::max(1, len(model.vertices) // 1000)]
    sampled_raw = transform(sampled, plan["source_to_raw"])
    frames, homographies, errors = [], [], []
    for i, (path, e, k, size, c) in enumerate(zip(images, es, ks, sizes, plan["c2ws"])):
        with Image.open(path) as image:
            rgba = np.asarray(image)
        height, width = rgba.shape[:2]
        if rgba.ndim != 3 or rgba.shape[2] != 4 or list(size) != [height, width]:
            raise ValueError("RGBA dimensions must match the original camera calibration")
        if not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0:
            raise ValueError("Invalid focal length")
        side = max(height, width)
        if width != height:
            corners = np.array([[0, 0, 1.], [width, 0, 1.],
                                [0, height, 1.], [width, height, 1.]])
            rays = corners @ np.linalg.inv(k).T
            side = max(side, int(np.ceil(2 * np.max(abs(rays[:, :2])) * k[0, 0])))
        target = np.array([[k[0, 0], 0, side / 2], [0, k[0, 0], side / 2], [0, 0, 1.]])
        h = target @ np.linalg.inv(k)
        actual = cv2.warpPerspective(rgba, h, (side, side), flags=cv2.INTER_LANCZOS4,
                                    borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
        name = f"{i:02d}.png"
        Image.fromarray(actual).save(views / name)
        frames.append(dict(file_path=name, name=f"view_{i+1}",
                           camera_angle_x=float(2 * np.arctan(side / (2 * k[0, 0]))),
                           transform_matrix=c.tolist()))
        src_cam = transform(sampled, np.vstack([e, [0, 0, 0, 1]]))
        source_uv = src_cam @ k.T @ h.T
        source_uv = source_uv[:, :2] / source_uv[:, 2:]
        raw_e = FLIP @ np.linalg.inv(plan["conditioning"] @ c) @ GRID
        raw_cam = transform(sampled_raw, raw_e)
        raw_uv = raw_cam @ target.T
        raw_uv = raw_uv[:, :2] / raw_uv[:, 2:]
        valid = (src_cam[:, 2] > .0001) & (raw_cam[:, 2] > .0001)
        if not valid.any():
            raise ValueError("No positive-depth structure points for an input camera")
        errors.append(float(np.max(abs(source_uv[valid] - raw_uv[valid]))))
        homographies.append(h.tolist())
    if max(errors) > 1e-5:
        raise ValueError("The conditioning transform changed camera projection")
    (views / "transforms.json").write_text(json.dumps(dict(mesh_scale=1., frames=frames)))
    np.savez(work / "structure.npz", vertices=raw, faces=np.asarray(model.faces))
    receipt = dict(frame=frame, views=len(images), conditioning_scale=plan["scale"],
                   source_to_raw=plan["source_to_raw"].tolist(),
                   native_to_source=plan["native_to_source"].tolist(),
                   rectifications=homographies, projection_max_px=errors,
                   input_vertices=len(model.vertices), input_faces=len(model.faces),
                   output_frame="original Twin right-handed Y-up; original units",
                   mesh_source="full Twin prediction", cameras_source="Twin predictions; no GT")
    return receipt
