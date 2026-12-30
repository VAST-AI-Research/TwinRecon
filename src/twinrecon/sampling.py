#!/usr/bin/env python3

from __future__ import annotations

from typing import *

import torch

from twinrecon.encoders import VGGTImageEncoderOutput

from typing import Any

from twinrecon.guidance import combine_branch_predictions, needs_unconditional_forward

@torch.inference_mode()
def encode_conditions(batch: dict[str, Any], job_config: Any, dino: torch.nn.Module, vggt: torch.nn.Module, *, device: torch.device, dtype: torch.dtype, unconditional: bool, geometry_only: bool=False) -> dict[str, Any]:
    dino_images = batch['cond_images'].to(device=device, dtype=dtype)
    vggt_images = batch['cond_images_2'].to(device=device, dtype=dtype)
    if unconditional and (not geometry_only):
        dino_images = torch.zeros_like(dino_images)
        vggt_images = torch.zeros_like(vggt_images)
    token_mask = None
    if bool(job_config.mask_image_tokens):
        token_mask = batch.get('cond_images_token_mask')
        if isinstance(token_mask, torch.Tensor):
            token_mask = token_mask.to(device=device)
    vggt_output_raw = vggt(vggt_images)
    vggt_output = vggt_output_raw if isinstance(vggt_output_raw, VGGTImageEncoderOutput) else VGGTImageEncoderOutput(tokens=vggt_output_raw)
    if job_config.pointmap_condition_mode == 'dense_xyz_depth' and vggt_output.pointmap_dense_cond is None:
        raise RuntimeError('TwinReconC dense mode requires VGGT point/depth conditions.')
    conditions: dict[str, Any] = {'dino_tokens_raw': dino(dino_images, token_mask=token_mask), 'vggt_tokens_raw': vggt_output.tokens, 'vggt_dense_raw': vggt_output.pointmap_dense_cond}
    if unconditional and geometry_only:
        zero_dino = dino(torch.zeros_like(dino_images), token_mask=token_mask)
        zero_vggt_raw = vggt(torch.zeros_like(vggt_images))
        zero_vggt = zero_vggt_raw if isinstance(zero_vggt_raw, VGGTImageEncoderOutput) else VGGTImageEncoderOutput(tokens=zero_vggt_raw)
        conditions['geometry_dino_tokens_raw'] = zero_dino
        conditions['geometry_vggt_tokens_raw'] = zero_vggt.tokens
    if 'cond_indices' in batch:
        conditions['encoder_hidden_states_indices'] = batch['cond_indices'].to(device=device)
    if 'class_labels' in batch:
        conditions['class_labels'] = batch['class_labels'].to(device=device)
    return conditions

def expand_sigma(sigma: torch.Tensor, target_ndim: int) -> torch.Tensor:
    while sigma.ndim < target_ndim:
        sigma = sigma.unsqueeze(-1)
    return sigma

def model_forward(model: torch.nn.Module, latents: torch.Tensor, timesteps: torch.Tensor, pointmaps: torch.Tensor, conditions: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
    model_dtype = next(model.parameters()).dtype
    model_latents = latents.to(dtype=model_dtype)
    model_pointmaps = pointmaps.to(dtype=model_dtype)
    model_timesteps = timesteps.to(dtype=model_dtype)
    output = model(model_latents, model_timesteps, conditions['dino_tokens_raw'], pointmap_hidden_states=model_pointmaps, pointmap_timestep=model_timesteps, vggt_tokens_raw=conditions['vggt_tokens_raw'], vggt_dense_raw=conditions.get('vggt_dense_raw'), encoder_hidden_states_indices=conditions.get('encoder_hidden_states_indices'), class_labels=conditions.get('class_labels'), geometry_dino_tokens_raw=conditions.get('geometry_dino_tokens_raw'), geometry_vggt_tokens_raw=conditions.get('geometry_vggt_tokens_raw'), clean_hidden_states=model_latents, return_dict=True)
    if output.pointmap_sample is None:
        raise RuntimeError('TwinReconC inference expected pointmap x0 output.')
    return (output.sample, output.pointmap_sample)

@torch.inference_mode()
def run_denoise(model: torch.nn.Module, batch: dict[str, Any], conditional: dict[str, Any], unconditional: dict[str, Any] | None, job_config: Any, *, device: torch.device, dtype: torch.dtype, sample_steps: int, seed: int, geometry_guidance_scale: float, pointmap_guidance_scale: float) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    cond_images = batch['cond_images']
    if cond_images.ndim != 5:
        raise ValueError(f'cond_images must be [B,V,C,H,W], got {tuple(cond_images.shape)}')
    (batch_size, num_views) = (int(cond_images.shape[0]), int(cond_images.shape[1]))
    pointmap_masks = batch['pointmap_masks'].to(device=device).bool()
    if pointmap_masks.shape[:2] != (batch_size, num_views):
        raise ValueError(f'pointmap_masks must have the same batch/view dimensions as cond_images: {tuple(pointmap_masks.shape)} vs {tuple(cond_images.shape)}')
    base_model = model.get_base_model() if hasattr(model, 'get_base_model') else model
    geometry_resolution = int(base_model.geometry.max_seq_len_1d)
    geometry_channels = int(base_model.geometry.patch_embedding.in_channels)
    pointmap_size = int(base_model.pointmap.image_size)
    pointmap_channels = int(base_model.pointmap.channels)
    latent_shape = (batch_size, geometry_resolution ** 3, geometry_channels)
    pointmap_shape = (batch_size, num_views, pointmap_size, pointmap_size, pointmap_channels)
    generator = torch.Generator(device=device).manual_seed(int(seed))
    latents = torch.randn(latent_shape, generator=generator, device=device, dtype=dtype) * float(job_config.noise_std)
    pointmaps = torch.randn(pointmap_shape, generator=generator, device=device, dtype=dtype) * float(job_config.noise_std)
    sample_shift = float(job_config.sampling_shift)
    if sample_shift not in (1.0, 3.0):
        raise ValueError(f'TwinReconC inference supports sample_val_shift=1 or 3, got {sample_shift}.')
    use_shifted_sampling = sample_shift != 1.0
    if use_shifted_sampling:
        from diffusers import FlowMatchEulerDiscreteScheduler

        scheduler_geometry = FlowMatchEulerDiscreteScheduler(
            num_train_timesteps=int(job_config.num_train_timesteps), shift=sample_shift
        )
        scheduler_pointmap = FlowMatchEulerDiscreteScheduler(
            num_train_timesteps=int(job_config.num_train_timesteps), shift=sample_shift
        )
        scheduler_geometry.set_timesteps(sample_steps, device=device)
        scheduler_pointmap.set_timesteps(sample_steps, device=device)
        sigmas = None
    else:
        scheduler_geometry = None
        scheduler_pointmap = None
        sigmas = torch.linspace(1.0, 0.0, sample_steps + 1, device=device, dtype=torch.float32)
    trace: list[dict[str, Any]] = []
    pointmap_x0_trace: list[torch.Tensor] = []
    use_unconditional = needs_unconditional_forward(geometry_guidance_scale, pointmap_guidance_scale)
    if use_unconditional and unconditional is None:
        raise ValueError('Guided inference requires unconditional conditions.')
    model.eval()
    for denoise_idx in range(sample_steps):
        if use_shifted_sampling:
            assert scheduler_geometry is not None
            timestep = scheduler_geometry.timesteps[denoise_idx]
            sigma = scheduler_geometry.sigmas[denoise_idx].to(device=device, dtype=torch.float32)
            sigma_next = scheduler_geometry.sigmas[denoise_idx + 1].to(device=device, dtype=torch.float32)
        else:
            assert sigmas is not None
            sigma = sigmas[denoise_idx]
            sigma_next = sigmas[denoise_idx + 1]
            timestep = sigma * job_config.num_train_timesteps
        timesteps = torch.full((latents.shape[0],), float(timestep.item()), device=device, dtype=dtype)
        invalid_noise = torch.randn(pointmaps.shape, generator=generator, device=device, dtype=dtype) * float(job_config.noise_std)
        network_pointmaps = torch.where(pointmap_masks.unsqueeze(-1), pointmaps, invalid_noise)
        (geometry_cond, pointmap_cond) = model_forward(model, latents, timesteps, network_pointmaps, conditional)
        geometry_uncond = None
        pointmap_uncond = None
        if use_unconditional:
            (geometry_uncond, pointmap_uncond) = model_forward(model, latents, timesteps, network_pointmaps, unconditional)
        (geometry_prediction, pointmap_x0) = combine_branch_predictions(geometry_conditional=geometry_cond, geometry_unconditional=geometry_uncond, pointmap_conditional=pointmap_cond, pointmap_unconditional=pointmap_uncond, geometry_guidance_scale=geometry_guidance_scale, pointmap_guidance_scale=pointmap_guidance_scale)
        sigma_pointmap = expand_sigma(sigma.to(dtype=pointmaps.dtype), pointmaps.ndim)
        pointmap_velocity = (pointmaps - pointmap_x0) / sigma_pointmap.clamp_min(1e-08)
        if use_shifted_sampling:
            assert scheduler_geometry is not None and scheduler_pointmap is not None
            latents = scheduler_geometry.step(geometry_prediction.float(), timestep, latents, return_dict=False)[0]
            pointmaps = scheduler_pointmap.step(pointmap_velocity.float(), timestep, pointmaps, return_dict=False)[0]
        else:
            delta_sigma = (sigma_next - sigma).to(dtype=dtype)
            latents = latents + delta_sigma * geometry_prediction
            pointmaps = pointmaps + delta_sigma * pointmap_velocity
        pointmap_x0_trace.append(pointmap_x0.detach().to(device='cpu', dtype=torch.float32))
        trace.append({'step': denoise_idx, 'sigma': float(sigma.item()), 'sigma_next': float(sigma_next.item()), 'guidance_scale_3d': float(geometry_guidance_scale), 'guidance_scale_pointmap': float(pointmap_guidance_scale), 'pred_3d_cond_abs_mean': float(geometry_cond.float().abs().mean().item()), 'pred_3d_uncond_abs_mean': None if geometry_uncond is None else float(geometry_uncond.float().abs().mean().item()), 'pred_3d_guided_abs_mean': float(geometry_prediction.float().abs().mean().item()), 'pred_pointmap_cond_abs_mean': float(pointmap_cond.float().abs().mean().item()), 'pred_pointmap_uncond_abs_mean': None if pointmap_uncond is None else float(pointmap_uncond.float().abs().mean().item()), 'pred_pointmap_guided_abs_mean': float(pointmap_x0.float().abs().mean().item()), 'latent_mean': float(latents.float().mean().item()), 'latent_std': float(latents.float().std().item()), 'pointmap_mean': float(pointmaps.float().mean().item()), 'pointmap_std': float(pointmaps.float().std().item())})
    metrics = {'pred_pointmaps_norm': pointmaps.detach(), 'pointmap_masks': pointmap_masks.detach(), 'pointmap_x0_trace_norm': pointmap_x0_trace, 'pred_latents': latents.detach(), 'vggt_dense_cond': None if conditional.get('vggt_dense_raw') is None else conditional['vggt_dense_raw'].detach(), 'num_views': int(pointmaps.shape[1]), 'input_mask_valid_ratio': pointmap_masks.float().mean().detach(), 'final_latent_mean': latents.float().mean().detach(), 'final_latent_std': latents.float().std().detach()}
    return (metrics, trace)
