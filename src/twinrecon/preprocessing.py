from __future__ import annotations

from typing import *

from PIL import Image

from pathlib import Path

from typing import Sequence, Any

import numpy as np, torch, torch.nn.functional as F

INPUT_CONTRACT_VERSION = 'twinreconc_rgba_dataset_noaug_v1'

def normalize_background(value: Any) -> np.ndarray:
    values = [value] * 3 if isinstance(value, (int, float)) else list(value)
    background = np.asarray(values, dtype=np.float32)
    if background.shape != (3,):
        raise ValueError(f'Expected RGB background, got {background}')
    if background.max() > 1.0:
        background = background / 255.0
    return np.clip(background, 0.0, 1.0)

def load_rgba_images(image_paths: Sequence[str | Path]) -> list[Image.Image]:
    paths = [Path(path) for path in image_paths]
    if not paths:
        raise ValueError('At least one input image is required.')
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f'Input images are missing: {missing[:10]}')
    return [Image.open(path).convert('RGBA') for path in paths]

def _as_rgba_array(image: Image.Image | np.ndarray) -> np.ndarray:
    if isinstance(image, Image.Image):
        return np.asarray(image.convert('RGBA'), dtype=np.uint8)
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[-1] not in (3, 4):
        raise ValueError(f'Expected RGB/RGBA image, got shape {array.shape}')
    if array.dtype != np.uint8:
        raise TypeError(f'Expected uint8 RGB/RGBA image, got {array.dtype}')
    if array.shape[-1] == 3:
        alpha = np.full((*array.shape[:2], 1), 255, dtype=np.uint8)
        array = np.concatenate([array, alpha], axis=-1)
    return array

def _resize_with_nearest_index(array: np.ndarray, target_size: int) -> np.ndarray:
    size_src = int(array.shape[0])
    if array.shape[1] != size_src:
        raise ValueError(f'Nearest-index resize requires a square input, got {array.shape}')
    yy = np.rint((np.arange(target_size) + 0.5) * size_src / target_size - 0.5).astype(np.int64)
    xx = np.rint((np.arange(target_size) + 0.5) * size_src / target_size - 0.5).astype(np.int64)
    yy = np.clip(yy, 0, size_src - 1)
    xx = np.clip(xx, 0, size_src - 1)
    return array[yy[:, None], xx[None, :]]

def _pointmap_image_hw(crop_pad_info: dict[str, int], target_size: int) -> np.ndarray:
    """Map each predicted pointmap pixel back to the source RGBA pixel."""
    original_h = int(crop_pad_info['original_h'])
    original_w = int(crop_pad_info['original_w'])
    (yy, xx) = np.meshgrid(np.arange(original_h, dtype=np.int64), np.arange(original_w, dtype=np.int64), indexing='ij')
    source_hw = np.stack([yy, xx], axis=-1)
    h0 = int(crop_pad_info['h0'])
    h1 = int(crop_pad_info['h1'])
    w0 = int(crop_pad_info['w0'])
    w1 = int(crop_pad_info['w1'])
    size_padded = int(crop_pad_info['size_padded'])
    start_h = int(crop_pad_info['start_h'])
    start_w = int(crop_pad_info['start_w'])
    padded = np.zeros((size_padded, size_padded, 2), dtype=np.int64)
    padded[start_h:start_h + (h1 - h0), start_w:start_w + (w1 - w0)] = source_hw[h0:h1, w0:w1]
    return _resize_with_nearest_index(padded, target_size)

def preprocess_rgba_view(image: Image.Image | np.ndarray, *, cond_size: int, dense_size: int, pointmap_source_size: int, pointmap_target_size: int, pointmap_mask_threshold: float, padding_ratio: float, background: np.ndarray) -> dict[str, Any]:
    """Prepare an RGBA view with deterministic cropping, padding and masks."""
    if cond_size <= 0 or dense_size <= 0 or pointmap_source_size <= 0:
        raise ValueError('Image and pointmap sizes must be positive.')
    if pointmap_target_size <= 0:
        raise ValueError('pointmap_target_size must be positive.')
    if not 0.0 <= padding_ratio < 1.0:
        raise ValueError('padding_ratio must be in [0, 1).')
    if not 0.0 <= pointmap_mask_threshold <= 1.0:
        raise ValueError('pointmap_mask_threshold must be in [0, 1].')
    rgba_u8 = _as_rgba_array(image)
    rgba = rgba_u8.astype(np.float32) / 255.0
    alpha = rgba[..., 3]
    (pixels_y, pixels_x) = np.where(alpha > 0)
    if len(pixels_y) == 0:
        raise ValueError('Input image has no foreground pixels in its alpha channel.')
    (height, width) = alpha.shape
    h0 = max(int(pixels_y.min()) - 1, 0)
    h1 = min(int(pixels_y.max()) + 1, height)
    w0 = max(int(pixels_x.min()) - 1, 0)
    w1 = min(int(pixels_x.max()) + 1, width)
    foreground_h = h1 - h0
    foreground_w = w1 - w0
    padded_size = int(max(foreground_h, foreground_w) / (1.0 - padding_ratio))
    padded_size = max(padded_size, foreground_h, foreground_w)
    start_h = (padded_size - foreground_h) // 2
    start_w = (padded_size - foreground_w) // 2
    rgba_padded = np.zeros((padded_size, padded_size, 4), dtype=np.float32)
    rgba_padded[start_h:start_h + foreground_h, start_w:start_w + foreground_w] = rgba[h0:h1, w0:w1]
    alpha_padded = rgba_padded[..., 3:4]
    composited = rgba_padded[..., :3] * alpha_padded + background[None, None] * (1.0 - alpha_padded)
    processed = Image.fromarray((composited * 255.0).clip(0, 255).astype(np.uint8)).resize((cond_size, cond_size), Image.Resampling.LANCZOS)
    cond_image = torch.from_numpy(np.asarray(processed, dtype=np.float32).copy() / 255.0).permute(2, 0, 1)
    dense_pil = processed.resize((dense_size, dense_size), Image.Resampling.LANCZOS)
    dense_image = torch.from_numpy(np.asarray(dense_pil, dtype=np.float32).copy() / 255.0).permute(2, 0, 1)
    alpha_pil = Image.fromarray((alpha_padded[..., 0] * 255.0).clip(0, 255).astype(np.uint8)).resize((cond_size, cond_size), Image.Resampling.LANCZOS)
    token_mask = torch.nn.functional.max_pool2d(torch.from_numpy(np.asarray(alpha_pil) > 0).float()[None, None], kernel_size=16, stride=16)[0, 0].bool()
    pointmap_mask = _resize_with_nearest_index(alpha_padded[..., 0] > 0, pointmap_source_size)
    pointmap_mask_tensor = torch.from_numpy(pointmap_mask.astype(np.float32))
    if pointmap_source_size != pointmap_target_size:
        pointmap_mask_tensor = F.interpolate(pointmap_mask_tensor[None, None], size=(pointmap_target_size, pointmap_target_size), mode='bilinear', align_corners=False)[0, 0]
    pointmap_mask_tensor = pointmap_mask_tensor >= pointmap_mask_threshold
    return {'cond_image': cond_image, 'dense_image': dense_image, 'token_mask': token_mask, 'pointmap_mask': pointmap_mask_tensor, 'processed_image': processed, 'crop_pad_info': {'h0': h0, 'h1': h1, 'w0': w0, 'w1': w1, 'height_fg': foreground_h, 'width_fg': foreground_w, 'size_padded': padded_size, 'start_h': start_h, 'start_w': start_w, 'original_h': height, 'original_w': width, 'image_size': cond_size}}

def preprocess_images(images: Sequence[Image.Image | np.ndarray], *, cond_size: int, dense_size: int, pointmap_source_size: int, pointmap_target_size: int, pointmap_mask_threshold: float, padding_ratio: float, background: Any, expected_views: int=4) -> dict[str, Any]:
    if len(images) != expected_views:
        raise ValueError(f'Expected {expected_views} ordered views, got {len(images)}')
    background_rgb = normalize_background(background)
    views = [preprocess_rgba_view(image, cond_size=cond_size, dense_size=dense_size, pointmap_source_size=pointmap_source_size, pointmap_target_size=pointmap_target_size, pointmap_mask_threshold=pointmap_mask_threshold, padding_ratio=padding_ratio, background=background_rgb) for image in images]
    return {'cond_images': torch.stack([view['cond_image'] for view in views], dim=0).unsqueeze(0), 'cond_images_2': torch.stack([view['dense_image'] for view in views], dim=0).unsqueeze(0), 'cond_images_token_mask': torch.stack([view['token_mask'] for view in views], dim=0).unsqueeze(0), 'pointmap_masks': torch.stack([view['pointmap_mask'] for view in views], dim=0).unsqueeze(0), 'pointmap_image_hw': torch.from_numpy(np.stack([_pointmap_image_hw(view['crop_pad_info'], pointmap_target_size) for view in views], axis=0)).unsqueeze(0), 'processed_images': [view['processed_image'] for view in views], 'crop_pad_infos': [view['crop_pad_info'] for view in views], 'preprocessing': {'input_contract_version': INPUT_CONTRACT_VERSION, 'cond_image_size': int(cond_size), 'cond_image_size_2': int(dense_size), 'pointmap_size': int(pointmap_source_size), 'pointmap_source_size': int(pointmap_source_size), 'pointmap_target_size': int(pointmap_target_size), 'pointmap_mask_threshold': float(pointmap_mask_threshold), 'padding_ratio': float(padding_ratio), 'background_rgb': background_rgb.tolist(), 'random_crop': False, 'random_padding': False, 'random_background': False, 'color_augmentation': False}}
