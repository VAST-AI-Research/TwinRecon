#!/usr/bin/env python3

from __future__ import annotations

from typing import *

import numpy as np, torch

from typing import Any

from PIL import Image

def map_resized_intrinsics_to_original(intrinsics_processed: np.ndarray, *, processed_height: int, processed_width: int, original_height: int, original_width: int) -> np.ndarray:
    """Map K from a full-frame resize back to source-image pixels."""
    if min(processed_height, processed_width, original_height, original_width) <= 0:
        raise ValueError('Image sizes must be positive')
    K = np.asarray(intrinsics_processed, dtype=np.float64).copy()
    scale_x = float(original_width) / float(processed_width)
    scale_y = float(original_height) / float(processed_height)
    K[0, 0] *= scale_x
    K[0, 2] *= scale_x
    K[1, 1] *= scale_y
    K[1, 2] *= scale_y
    return K

def preprocess_vggt_nocrop_images(images: list[Any], *, target_size: int, background: Any) -> tuple[torch.Tensor, list[list[int]]]:
    """Build the historical ReconViaGen full-frame VGGT input.

    TwinReconC's denoiser receives tight crop/pad inputs. Camera recovery must
    not reuse those crops: changing each view's principal point independently
    destroys the multi-view camera geometry. The frozen VGGT camera head instead
    consumes the original canvas, alpha-composited and resized as a whole.
    """
    if not images:
        raise ValueError('At least one image is required for VGGT')
    if target_size <= 0:
        raise ValueError(f'target_size must be positive, got {target_size}')
    background_rgb = np.asarray(background, dtype=np.float32)
    if background_rgb.ndim == 0:
        background_rgb = np.repeat(background_rgb, 3)
    if background_rgb.shape != (3,):
        raise ValueError(f'Expected RGB background, got {background_rgb}')
    if float(background_rgb.max()) > 1.0:
        background_rgb = background_rgb / 255.0
    tensors: list[torch.Tensor] = []
    sizes: list[list[int]] = []
    for image in images:
        rgba = _as_rgba_array(image).astype(np.float32) / 255.0
        alpha = rgba[..., 3:4]
        rgb = rgba[..., :3] * alpha + background_rgb[None, None] * (1.0 - alpha)
        (original_height, original_width) = rgb.shape[:2]
        resized = Image.fromarray((rgb * 255.0).clip(0, 255).astype(np.uint8)).resize((target_size, target_size), Image.Resampling.LANCZOS)
        tensors.append(torch.from_numpy(np.asarray(resized, dtype=np.float32).copy() / 255.0).permute(2, 0, 1))
        sizes.append([int(original_height), int(original_width)])
    return (torch.stack(tensors, dim=0).unsqueeze(0), sizes)

def _resize_masked_bilinear_fields(fields: np.ndarray, mask: np.ndarray, *, target_size: int, mask_threshold: float) -> tuple[np.ndarray, np.ndarray]:
    """Resize fields with the same masked-bilinear rule used by TwinReconC.

    The training target first resizes ``field * mask`` and the mask with
    bilinear interpolation, then divides by the interpolated mask weight.
    Keeping this operation here is important for ``xy_coords``: a 74x74
    PointMap output pixel represents a weighted source-image coordinate, not
    the center-rounded source pixel used by the older ``image_hw`` sidecar.
    """
    fields = np.asarray(fields, dtype=np.float32)
    mask = np.asarray(mask, dtype=np.float32)
    if fields.ndim != 3 or fields.shape[-1] < 1:
        raise ValueError(f'Expected fields [H,W,C], got {fields.shape}')
    if mask.shape != fields.shape[:2]:
        raise ValueError(f'Mask shape {mask.shape} does not match {fields.shape[:2]}')
    if target_size <= 0:
        raise ValueError(f'target_size must be positive, got {target_size}')
    if not 0.0 <= float(mask_threshold) <= 1.0:
        raise ValueError(f'mask_threshold must be in [0,1], got {mask_threshold}')
    field_tensor = torch.from_numpy(fields * mask[..., None]).permute(2, 0, 1)[None]
    mask_tensor = torch.from_numpy(mask)[None, None]
    numerator = torch.nn.functional.interpolate(field_tensor, size=(target_size, target_size), mode='bilinear', align_corners=False)[0]
    weights = torch.nn.functional.interpolate(mask_tensor, size=(target_size, target_size), mode='bilinear', align_corners=False)[0, 0].clamp(0.0, 1.0)
    result = torch.zeros_like(numerator)
    valid = weights > 1e-06
    result[:, valid] = numerator[:, valid] / weights[valid].unsqueeze(0)
    return (result.permute(1, 2, 0).numpy(), weights.numpy() >= float(mask_threshold))

def _as_rgba_array(image: Any) -> np.ndarray:
    """Convert a PIL/RGB/RGBA input to the uint8 RGBA contract."""
    if hasattr(image, 'convert'):
        return np.asarray(image.convert('RGBA'), dtype=np.uint8)
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[-1] not in (3, 4) or array.dtype != np.uint8:
        raise ValueError(f'Expected uint8 RGB/RGBA image, got {array.shape} {array.dtype}')
    if array.shape[-1] == 3:
        array = np.concatenate([array, np.full((*array.shape[:2], 1), 255, dtype=np.uint8)], axis=-1)
    return array

def _resize_with_nearest_index(array: np.ndarray, target_size: int) -> np.ndarray:
    """Mirror the source-grid nearest resize used by TwinReconC preprocessing."""
    size_src = int(array.shape[0])
    if array.shape[1] != size_src:
        raise ValueError(f'Expected square array, got {array.shape}')
    if target_size == size_src:
        return array
    indices = np.rint((np.arange(target_size) + 0.5) * size_src / target_size - 0.5).astype(np.int64)
    indices = np.clip(indices, 0, size_src - 1)
    return array[indices[:, None], indices[None, :]]

def rebuild_pointmap_image_hw(image: Any, crop_pad_info: dict[str, Any], *, source_size: int, target_size: int, mask_threshold: float=0.5) -> tuple[np.ndarray, np.ndarray]:
    """Rebuild target-grid source pixels using TwinReconC's target resize.

    ``image_hw`` is stored as ``[row, column]`` in the original RGB image.
    The returned coordinates follow the exact crop/pad -> source-grid nearest
    -> masked-bilinear target-grid path used for TwinReconC pointmap targets.
    """
    rgba = _as_rgba_array(image)
    alpha = rgba[..., 3] > 0
    (original_h, original_w) = alpha.shape
    if int(crop_pad_info['original_h']) != original_h or int(crop_pad_info['original_w']) != original_w:
        raise ValueError('crop_pad_info original image size disagrees with image')
    (h0, h1) = (int(crop_pad_info['h0']), int(crop_pad_info['h1']))
    (w0, w1) = (int(crop_pad_info['w0']), int(crop_pad_info['w1']))
    size_padded = int(crop_pad_info['size_padded'])
    (start_h, start_w) = (int(crop_pad_info['start_h']), int(crop_pad_info['start_w']))
    if not (0 <= h0 < h1 <= original_h and 0 <= w0 < w1 <= original_w):
        raise ValueError('Invalid crop bounds in crop_pad_info')
    if size_padded <= 0 or source_size <= 0 or target_size <= 0:
        raise ValueError('Crop and resize sizes must be positive')
    (yy, xx) = np.indices((original_h, original_w), dtype=np.int64)
    source_coords = np.zeros((size_padded, size_padded, 2), dtype=np.float32)
    source_mask = np.zeros((size_padded, size_padded), dtype=bool)
    source_coords[start_h:start_h + h1 - h0, start_w:start_w + w1 - w0] = np.stack([yy[h0:h1, w0:w1], xx[h0:h1, w0:w1]], axis=-1)
    source_mask[start_h:start_h + h1 - h0, start_w:start_w + w1 - w0] = alpha[h0:h1, w0:w1]
    source_coords = _resize_with_nearest_index(source_coords, source_size)
    source_mask = _resize_with_nearest_index(source_mask, source_size)
    (fields, valid) = _resize_masked_bilinear_fields(source_coords, source_mask, target_size=target_size, mask_threshold=mask_threshold)
    return (fields.astype(np.float32), valid)

# Intrinsics calculation adapted from VGGT's vggt/utils/pose_enc.py.
# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
# See _vendor/vggt/LICENSE.txt.
def _estimate_processed_intrinsics(vggt: Any, images: torch.Tensor, *, device: torch.device, dtype: torch.dtype) -> np.ndarray:
    """Compute resized-image intrinsics from the frozen VGGT camera head."""
    model = vggt.model
    model_input = images.to(device=device, dtype=dtype)
    height, width = map(int, images.shape[-2:])
    with torch.inference_mode():
        model_dtype = next(model.parameters()).dtype
        (aggregated, _) = model.aggregator(model_input.to(model_dtype))
        pose = model.camera_head(aggregated)[-1].float()
        fov_h, fov_w = pose[..., 7], pose[..., 8]
        intrinsics = torch.zeros(pose.shape[:2] + (3, 3), device=pose.device)
        intrinsics[..., 0, 0] = (width / 2.0) / torch.tan(fov_w / 2.0)
        intrinsics[..., 1, 1] = (height / 2.0) / torch.tan(fov_h / 2.0)
        intrinsics[..., 0, 2] = width / 2
        intrinsics[..., 1, 2] = height / 2
        intrinsics[..., 2, 2] = 1.0
    intrinsics_result = intrinsics[0].detach().cpu().numpy().astype(np.float64)
    if intrinsics_result.ndim != 3 or intrinsics_result.shape[1:] != (3, 3):
        raise ValueError(f'Unexpected VGGT intrinsics shape: {intrinsics_result.shape}')
    if not np.isfinite(intrinsics_result).all() or np.any(intrinsics_result[:, :2, :2].diagonal(axis1=1, axis2=2) <= 0):
        raise ValueError('VGGT produced invalid focal lengths')
    return intrinsics_result

def _solve_one_camera(points: np.ndarray, mask: np.ndarray, image_hw: np.ndarray, K: np.ndarray, *, image_height: int, image_width: int, max_points: int, iterations: int, reprojection_error: float) -> tuple[np.ndarray, dict[str, Any]]:
    try:
        import cv2
    except Exception as error:
        raise RuntimeError('Camera postprocess requires a working OpenCV installation') from error
    valid = mask & np.isfinite(points).all(axis=-1) & np.isfinite(image_hw).all(axis=-1)
    valid &= image_hw[..., 0] >= 0
    valid &= image_hw[..., 1] >= 0
    valid &= image_hw[..., 0] < image_height
    valid &= image_hw[..., 1] < image_width
    (ys, xs) = np.where(valid)
    if len(xs) < 6:
        raise ValueError(f'Not enough valid PointMap pixels for PnP: {len(xs)}')
    if max_points > 0 and len(xs) > max_points:
        selected = np.linspace(0, len(xs) - 1, max_points, dtype=np.int64)
        (ys, xs) = (ys[selected], xs[selected])
    object_points = np.ascontiguousarray(points[ys, xs].astype(np.float64))
    image_points = np.ascontiguousarray(image_hw[ys, xs][:, [1, 0]].astype(np.float64))
    solved = False
    solver = 'SQPNP'
    rvec = tvec = inliers = None
    for (flags, name) in ((cv2.SOLVEPNP_SQPNP, 'SQPNP'), (cv2.SOLVEPNP_EPNP, 'EPNP')):
        try:
            (solved, rvec, tvec, inliers) = cv2.solvePnPRansac(object_points, image_points, np.ascontiguousarray(K, dtype=np.float64), None, iterationsCount=int(iterations), reprojectionError=float(reprojection_error), confidence=0.999, flags=flags)
        except cv2.error:
            solved = False
        if solved:
            solver = name
            break
    if not solved or rvec is None or tvec is None:
        raise ValueError('OpenCV solvePnPRansac failed')
    (rotation, _) = cv2.Rodrigues(rvec)
    extrinsic = np.concatenate([rotation, np.asarray(tvec).reshape(3, 1)], axis=1)
    (projected, _) = cv2.projectPoints(object_points, rvec, tvec, K, None)
    projected = projected.reshape(-1, 2)
    errors = np.linalg.norm(projected - image_points, axis=1)
    inlier_count = int(len(inliers)) if inliers is not None else 0
    return (extrinsic.astype(np.float64), {'solver': solver, 'num_points': int(len(object_points)), 'num_inliers': inlier_count, 'inlier_ratio': float(inlier_count / len(object_points)), 'reprojection_rmse_px': float(np.sqrt(np.mean(errors ** 2))), 'reprojection_median_px': float(np.median(errors)), 'reprojection_max_px': float(np.max(errors))})

def validate_camera_arrays(extrinsics: np.ndarray, intrinsics: np.ndarray, *, num_views: int) -> None:
    """Validate the shared Reader V2 camera NPZ contract before completion."""
    extrinsics = np.asarray(extrinsics)
    intrinsics = np.asarray(intrinsics)
    if extrinsics.shape != (num_views, 3, 4):
        raise ValueError(f'Unexpected recovered extrinsics shape: {extrinsics.shape}')
    if intrinsics.shape != (num_views, 3, 3):
        raise ValueError(f'Unexpected recovered intrinsics shape: {intrinsics.shape}')
    if not np.isfinite(extrinsics).all() or not np.isfinite(intrinsics).all():
        raise ValueError('Recovered cameras contain NaN/Inf')
    if np.any(intrinsics[:, 0, 0] <= 0) or np.any(intrinsics[:, 1, 1] <= 0):
        raise ValueError('Recovered cameras contain non-positive focal lengths')
    if not np.allclose(intrinsics[:, 2, :], np.asarray([0.0, 0.0, 1.0])):
        raise ValueError('Recovered camera intrinsics must have homogeneous bottom row [0,0,1]')

def pointmap_camera_geometry_diagnostics(extrinsics: np.ndarray, intrinsics: np.ndarray, pointmaps: np.ndarray, masks: np.ndarray, image_sizes_hw: list[tuple[int, int]], *, min_positive_depth_ratio: float=0.9) -> list[dict[str, Any]]:
    """Validate OpenCV W2C direction and calibration against PointMap geometry.

    This is a structural, GT-free gate.  It deliberately does not compare one
    view to another: a geometrically inconsistent generated PointMap is a real
    model error that the Camera metrics must retain rather than repair.
    """
    extrinsics = np.asarray(extrinsics, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    pointmaps = np.asarray(pointmaps, dtype=np.float64)
    masks = np.asarray(masks, dtype=bool)
    num_views = len(extrinsics)
    validate_camera_arrays(extrinsics, intrinsics, num_views=num_views)
    if pointmaps.ndim != 4 or pointmaps.shape != (*masks.shape, 3):
        raise ValueError(f'PointMaps/masks must be [V,H,W,3]/[V,H,W], got {pointmaps.shape}/{masks.shape}')
    if len(pointmaps) != num_views or len(image_sizes_hw) != num_views:
        raise ValueError('Camera, PointMap, mask, and image view counts must agree')
    result: list[dict[str, Any]] = []
    for view in range(num_views):
        rotation = extrinsics[view, :, :3]
        determinant = float(np.linalg.det(rotation))
        orthogonality_error = float(np.max(np.abs(rotation @ rotation.T - np.eye(3, dtype=np.float64))))
        if abs(determinant - 1.0) > 0.001 or orthogonality_error > 0.001:
            raise ValueError(f'Camera view {view} is not a proper rotation: det={determinant}, orthogonality_error={orthogonality_error}')
        (height, width) = (int(value) for value in image_sizes_hw[view])
        if height <= 0 or width <= 0:
            raise ValueError(f'Camera view {view} has invalid image size {(height, width)}')
        principal_x = float(intrinsics[view, 0, 2])
        principal_y = float(intrinsics[view, 1, 2])
        if not (0.0 <= principal_x <= width and 0.0 <= principal_y <= height):
            raise ValueError(f'Camera view {view} principal point lies outside the source image: ({principal_x}, {principal_y}) vs {(height, width)}')
        valid = masks[view] & np.isfinite(pointmaps[view]).all(axis=-1)
        points = pointmaps[view][valid]
        if len(points) < 6:
            raise ValueError(f'Camera view {view} has only {len(points)} valid PointMap points')
        camera_points = points @ rotation.T + extrinsics[view, :, 3]
        positive_depth_ratio = float(np.mean(camera_points[:, 2] > 1e-06))
        if positive_depth_ratio < float(min_positive_depth_ratio):
            raise ValueError(f'Camera view {view} violates OpenCV W2C positive-depth direction: {positive_depth_ratio:.6f} < {min_positive_depth_ratio:.6f}')
        result.append({'view_index': int(view), 'rotation_determinant': determinant, 'rotation_orthogonality_max_abs': orthogonality_error, 'positive_depth_points': int(np.count_nonzero(camera_points[:, 2] > 1e-06)), 'finite_masked_points': int(len(points)), 'positive_depth_ratio': positive_depth_ratio, 'principal_point_inside_image': True})
    return result
