# Copyright 2025 The Wan Team and The HuggingFace Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Wan geometry patch projection and output modulation adapted for the
# TwinRecon geometry branch.

from __future__ import annotations

from typing import *

import torch, torch.nn as nn, math

from typing import Optional, Any, Dict, Literal, Tuple, Union

from dataclasses import dataclass

from diffusers.utils import BaseOutput, unscale_lora_layers, scale_lora_layers, USE_PEFT_BACKEND

from twinrecon.models.blocks import TwinReconCJointBlock

from einops import rearrange

from twinrecon.models.layers import get_normalization_layer, TimeAndViewConditionEmbedding, RotaryPosEmbed3D, RotaryPosEmbed4D

from diffusers.configuration_utils import register_to_config, ConfigMixin

from diffusers.models.cache_utils import CacheMixin

from diffusers.loaders import FromOriginalModelMixin, PeftAdapterMixin

from diffusers.models.modeling_utils import ModelMixin

@dataclass
class TwinReconCModelOutput(BaseOutput):
    sample: torch.Tensor
    pointmap_sample: torch.Tensor
    num_tokens: int = 0
    num_flops: int = 0
    weighting: Optional[torch.Tensor] = None

class TwinReconCGeometryBranch(nn.Module):
    """C-owned snapshot of the geometry non-block modules."""

    def __init__(self, *, patch_size: Tuple[int, int, int], dim: int, attention_head_dim: int, in_channels: int, out_channels: int, image_dim: int, image_dim_2: int, freq_dim: int, norm_type: str, eps: float, max_seq_len_1d: int, rope_theta: float, rope_percentage: float, use_rope4d: bool, rope_4d_xyz_percentage: float, position_multiplier: int, image_pos_embed_num_classes: int, num_classes: Optional[int], cross_attention_type: Literal['full', 'parallel']) -> None:
        super().__init__()
        if len(patch_size) != 3:
            raise ValueError('TwinRecon requires a 3D geometry patch size.')
        self.patch_size = patch_size
        self.dim = dim
        self.attention_head_dim = attention_head_dim
        self.max_seq_len_1d = max_seq_len_1d
        self.rope_theta = rope_theta
        self.rope_percentage = rope_percentage
        self.use_rope4d = use_rope4d
        self.rope_4d_xyz_percentage = rope_4d_xyz_percentage
        self.position_multiplier = position_multiplier
        self.patch_embedding = nn.Conv3d(in_channels, dim, kernel_size=patch_size, stride=patch_size)
        self.condition_embedder = TimeAndViewConditionEmbedding(dim=dim, time_freq_dim=freq_dim, time_proj_dim=dim * 6, image_embed_dim=image_dim, image_embed_dim_2=image_dim_2, image_pos_embed_num_classes=image_pos_embed_num_classes, num_classes=num_classes, norm_type=norm_type, mv_mode='concat' if cross_attention_type == 'full' else 'interleave', use_auxiliary_gate=False, use_vggt_gate=False, condition_pos_embed='view_index', condition_norm_out=False, condition_use_auxiliary_tokens=True, condition_use_view_type_embed=False)
        self.norm_out = get_normalization_layer(dim, norm_type, eps, elementwise_affine=False)
        self.proj_out = nn.Linear(dim, out_channels * math.prod(patch_size))
        self.scale_shift_table = nn.Parameter(torch.randn(1, 2, dim) / dim ** 0.5)
        self.pe: nn.Module
        self.register_buffer('pos_embed', None, persistent=False)

    def reset_position_embedding(self, device: torch.device) -> None:
        if self.use_rope4d:
            self.pe = RotaryPosEmbed4D(self.attention_head_dim, self.max_seq_len_1d * self.position_multiplier, self.rope_theta, self.rope_percentage, self.rope_4d_xyz_percentage).to(device)
        else:
            self.pe = RotaryPosEmbed3D(self.attention_head_dim, self.max_seq_len_1d * self.position_multiplier, self.rope_theta, self.rope_percentage).to(device)
        resolutions = [self.max_seq_len_1d // patch for patch in self.patch_size]
        positions = torch.meshgrid(*[torch.arange(resolution, device=device) for resolution in resolutions], indexing='ij')
        positions = torch.stack(positions, dim=-1).reshape(-1, 3)
        positions = positions * self.position_multiplier
        if self.use_rope4d:
            indices = torch.zeros((positions.shape[0], 1), dtype=torch.long, device=device)
            rotary = self.pe(positions, indices)
        else:
            rotary = self.pe(positions)
        self.pos_embed = rotary[None, None]

class TwinReconCPointmapBranch(nn.Module):
    """C-owned snapshot of PointmapRecon v0.4.1 non-block modules."""

    def __init__(self, *, dim: int, image_dim: int, image_dim_2: int, freq_dim: int, norm_type: str, eps: float, image_pos_embed_num_classes: int, num_classes: Optional[int], image_size: int, patch_size: int, channels: int, noisy_dim: int, cond_dim: int, dense_cond_source_size: int, dense_cond_patch_size: int, dense_cond_channels: int, dense_cond_encoder_mode: Literal['patchify_mlp'], condition_mode: Literal['dense_xyz_depth', 'latent_only'], max_views: int) -> None:
        super().__init__()
        if image_size % patch_size != 0:
            raise ValueError('Pointmap image size must be divisible by patch size.')
        if dim != noisy_dim + cond_dim:
            raise ValueError('TwinReconC dense-concat pointmap dim must equal noisy_dim + cond_dim.')
        self.dim = dim
        self.image_size = image_size
        self.patch_size = patch_size
        self.channels = channels
        self.grid_size = image_size // patch_size
        self.max_views = max_views
        self.noisy_dim = noisy_dim
        self.cond_dim = cond_dim
        self.dense_cond_source_size = dense_cond_source_size
        self.dense_cond_patch_size = dense_cond_patch_size
        self.dense_cond_channels = dense_cond_channels
        if dense_cond_source_size % dense_cond_patch_size != 0:
            raise ValueError('Dense condition source size must be divisible by its patch size.')
        dense_grid_size = dense_cond_source_size // dense_cond_patch_size
        if dense_grid_size != self.grid_size:
            raise ValueError(f'TwinRecon requires PointmapRecon v0.4.1-aligned token grids, got pointmap {image_size}/{patch_size}={self.grid_size} and dense condition {dense_cond_source_size}/{dense_cond_patch_size}={dense_grid_size}.')
        if dense_cond_encoder_mode != 'patchify_mlp':
            raise ValueError("TwinRecon snapshots PointmapRecon v0.4.1's patchify_mlp dense-condition path.")
        self.dense_cond_encoder_mode = dense_cond_encoder_mode
        if condition_mode not in {'dense_xyz_depth', 'latent_only'}:
            raise ValueError(f'Unsupported pointmap condition mode: {condition_mode!r}.')
        self.condition_mode = condition_mode
        self.dense_cond_patch_dim = dense_cond_patch_size * dense_cond_patch_size * dense_cond_channels
        self.patch_dim = patch_size * patch_size * channels
        self.condition_embedder = TimeAndViewConditionEmbedding(dim=dim, time_freq_dim=freq_dim, time_proj_dim=dim * 6, image_embed_dim=image_dim, image_embed_dim_2=image_dim_2, image_pos_embed_num_classes=image_pos_embed_num_classes, num_classes=num_classes, norm_type=norm_type, mv_mode='interleave')
        self.pointmap_patch_embedding = nn.Linear(self.patch_dim, noisy_dim)
        self.pointmap_image_condition_proj = nn.Linear(dim, cond_dim)
        self.pointmap_dense_condition_proj = nn.Sequential(nn.Linear(self.dense_cond_patch_dim, cond_dim), nn.SiLU(), nn.Linear(cond_dim, cond_dim))
        self.pointmap_condition_fuse = nn.Sequential(nn.Linear(cond_dim * 2, cond_dim), nn.SiLU(), nn.Linear(cond_dim, cond_dim))
        self.pointmap_noisy_stream_embed = nn.Parameter(torch.zeros(1, 1, noisy_dim))
        self.pointmap_cond_stream_embed = nn.Parameter(torch.zeros(1, 1, cond_dim))
        self.pointmap_view_embed = nn.Parameter(torch.zeros(1, max_views, 1, dim))
        self.pointmap_pos_embed = nn.Parameter(torch.zeros(1, 1, self.grid_size * self.grid_size, dim), requires_grad=False)
        self.pointmap_time_proj = nn.Linear(dim, dim * 6)
        self.pointmap_output_time_proj = nn.Linear(dim, dim)
        self.pointmap_norm_out = get_normalization_layer(dim, norm_type, eps, elementwise_affine=True)
        self.pointmap_proj_out = nn.Linear(dim, self.patch_dim)
        self.pointmap_scale_shift_table = nn.Parameter(torch.randn(1, 2, dim) / dim ** 0.5)

    def patchify(self, pointmaps: torch.Tensor) -> tuple[torch.Tensor, dict[str, int]]:
        if pointmaps.ndim != 5 or pointmaps.shape[-1] != self.channels:
            raise ValueError(f'Pointmaps must be [B,V,H,W,C], got {tuple(pointmaps.shape)}.')
        (batch_size, num_views, height, width, _) = pointmaps.shape
        if (height, width) != (self.image_size, self.image_size):
            raise ValueError(f'Expected {self.image_size}x{self.image_size} pointmaps, got {height}x{width}.')
        if num_views > self.max_views:
            raise ValueError(f'TwinReconC supports at most {self.max_views} views, got {num_views}.')
        patches = rearrange(pointmaps, 'b v (gh ph) (gw pw) c -> b (v gh gw) (ph pw c)', ph=self.patch_size, pw=self.patch_size)
        return (patches, {'batch_size': batch_size, 'num_views': num_views, 'grid_h': self.grid_size, 'grid_w': self.grid_size})

    def unpatchify(self, patches: torch.Tensor, patch_info: dict[str, int]) -> torch.Tensor:
        return rearrange(patches, 'b (v gh gw) (ph pw c) -> b v (gh ph) (gw pw) c', v=patch_info['num_views'], gh=patch_info['grid_h'], gw=patch_info['grid_w'], ph=self.patch_size, pw=self.patch_size, c=self.channels)

    def prepare_condition_assets(self, dino_tokens_raw: torch.Tensor, vggt_tokens_raw: torch.Tensor, vggt_dense_raw: Optional[torch.Tensor], encoder_hidden_states_indices: Optional[torch.Tensor]) -> dict[str, torch.Tensor]:
        if dino_tokens_raw.ndim != 4:
            raise ValueError(f'DINO condition must be [B,V,T,D], got {tuple(dino_tokens_raw.shape)}.')
        image_indices = torch.arange(dino_tokens_raw.shape[1], device=dino_tokens_raw.device).unsqueeze(0).expand(dino_tokens_raw.shape[0], -1)
        dino_tokens = self.condition_embedder.image_embedder(dino_tokens_raw, image_indices if encoder_hidden_states_indices is None else encoder_hidden_states_indices)
        if vggt_tokens_raw is None or vggt_tokens_raw.ndim != 5:
            raise ValueError('TwinRecon requires four-layer VGGT tokens.')
        (batch_size, num_layers) = vggt_tokens_raw.shape[:2]
        vggt_tokens = self.condition_embedder.image_embedder_2(rearrange(vggt_tokens_raw, 'b l v t d -> (b l) v t d'), None)
        vggt_tokens = rearrange(vggt_tokens, '(b l) v t d -> b l v t d', b=batch_size, l=num_layers)
        if self.condition_mode == 'latent_only':
            return {'dino_tokens': dino_tokens, 'vggt_tokens': vggt_tokens}
        if vggt_dense_raw is None or vggt_dense_raw.ndim != 5:
            raise ValueError('TwinRecon requires dense VGGT point/depth condition.')
        (dense_batch, num_views, dense_height, dense_width, channels) = vggt_dense_raw.shape
        if dense_batch != batch_size or channels != self.dense_cond_channels:
            raise ValueError('Dense VGGT condition shape is incompatible with the pointmap branch.')
        if (dense_height, dense_width) != (self.dense_cond_source_size, self.dense_cond_source_size):
            raise ValueError(f'TwinRecon expects PointmapRecon v0.4.1 dense condition resolution {self.dense_cond_source_size}x{self.dense_cond_source_size}, got {dense_height}x{dense_width}.')
        dense = rearrange(vggt_dense_raw, 'b v (gh ph) (gw pw) c -> b v (gh gw) (ph pw c)', ph=self.dense_cond_patch_size, pw=self.dense_cond_patch_size)
        dense_tokens = self.pointmap_dense_condition_proj(dense.type_as(dino_tokens))
        return {'dino_tokens': dino_tokens, 'vggt_tokens': vggt_tokens, 'vggt_dense_tokens': dense_tokens}

    def build_condition_tokens(self, assets: dict[str, torch.Tensor]) -> torch.Tensor:
        dino_tokens = assets['dino_tokens']
        condition = dino_tokens
        for (projection, vggt_layer) in zip(self.condition_embedder.block_proj, torch.unbind(assets['vggt_tokens'], dim=1)):
            fused = projection(torch.cat([vggt_layer, condition], dim=-1))
            condition = fused + dino_tokens
        condition = self.condition_embedder.norm_out(condition)
        grid_tokens = self.grid_size * self.grid_size
        if condition.shape[2] < grid_tokens:
            raise ValueError(f'Pointmap condition provides {condition.shape[2]} tokens, but {grid_tokens} are required.')
        image_tokens = self.pointmap_image_condition_proj(condition[:, :, -grid_tokens:])
        if self.condition_mode == 'latent_only':
            return image_tokens
        dense_tokens = assets['vggt_dense_tokens']
        return self.pointmap_condition_fuse(torch.cat([image_tokens, dense_tokens.type_as(image_tokens)], dim=-1))

    def embed_pointmaps(self, pointmaps: torch.Tensor, condition_tokens: torch.Tensor) -> tuple[torch.Tensor, dict[str, int]]:
        (patches, patch_info) = self.patchify(pointmaps)
        num_views = patch_info['num_views']
        grid_tokens = self.grid_size * self.grid_size
        if tuple(condition_tokens.shape[:3]) != (pointmaps.shape[0], num_views, grid_tokens):
            raise ValueError('Pointmap condition tokens are not aligned with the pointmap view grid.')
        condition_states = rearrange(condition_tokens, 'b v t d -> b (v t) d')
        noisy_states = self.pointmap_patch_embedding(patches)
        noisy_states = noisy_states + self.pointmap_noisy_stream_embed.type_as(noisy_states)
        condition_states = condition_states + self.pointmap_cond_stream_embed.type_as(condition_states)
        states = torch.cat([noisy_states, condition_states], dim=-1)
        view_embed = self.pointmap_view_embed[:, :num_views].expand(-1, -1, grid_tokens, -1)
        states = states + rearrange(view_embed, 'b v t d -> b (v t) d').type_as(states)
        return (states, patch_info)

    def embed_timestep(self, timestep: torch.Tensor, dtype_source: torch.Tensor, class_labels: Optional[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        timestep_features = self.condition_embedder.timesteps_proj(timestep)
        embedder_dtype = next(iter(self.condition_embedder.time_embedder.parameters())).dtype
        if timestep_features.dtype != embedder_dtype and embedder_dtype != torch.int8:
            timestep_features = timestep_features.to(embedder_dtype)
        temb = self.condition_embedder.time_embedder(timestep_features).type_as(dtype_source)
        if class_labels is not None:
            if self.condition_embedder.class_embedder is None:
                raise ValueError('class_labels were provided but class embedding is disabled.')
            class_embed = self.condition_embedder.class_embedder(class_labels)
            if class_embed.ndim == 3:
                class_embed = class_embed.sum(dim=1)
            temb = temb + class_embed
        activated = self.condition_embedder.act_fn(temb)
        output_temb = self.pointmap_output_time_proj(activated)
        block_temb = self.pointmap_time_proj(activated).unflatten(1, (6, -1))
        return (output_temb, block_temb)

    def project_output(self, states: torch.Tensor, output_temb: torch.Tensor, patch_info: dict[str, int]) -> torch.Tensor:
        (shift, scale) = (self.pointmap_scale_shift_table + output_temb.unsqueeze(1)).chunk(2, dim=1)
        states = (self.pointmap_norm_out(states.float()) * (1 + scale) + shift).type_as(states)
        return self.unpatchify(self.pointmap_proj_out(states), patch_info)

class TwinReconCModel(ModelMixin, ConfigMixin, PeftAdapterMixin, FromOriginalModelMixin, CacheMixin):
    """Independent TwinRecon dual-stream denoiser."""
    _supports_gradient_checkpointing = True
    _no_split_modules = ['TwinReconCJointBlock']
    _keep_in_fp32_modules = ['time_embedder', 'scale_shift_table', 'norm1', 'norm2', 'norm3']

    @register_to_config
    def __init__(self, patch_size: Tuple[int, int, int]=(1, 1, 1), num_attention_heads: int=12, attention_head_dim: int=128, in_channels: int=32, out_channels: int=32, image_dim: int=1280, image_dim_2: int=2048, freq_dim: int=256, geometry_ffn_dim: int=8960, pointmap_ffn_dim: int=6144, num_layers: int=28, geometry_norm_type: str='rms_norm', pointmap_norm_type: str='rms_norm', qk_norm: str='rms_norm_across_heads', cross_attn_norm: bool=True, eps: float=1e-06, max_seq_len_1d: int=16, rope_theta: float=10000.0, rope_percentage: float=1.0, use_rope4d: bool=True, rope_4d_xyz_percentage: float=0.75, position_multiplier: int=1, image_pos_embed_num_classes: int=4, pointmap_image_pos_embed_num_classes: int=6, ffn_type: Literal['conv', 'linear']='linear', num_classes: Optional[int]=None, geometry_cross_attention_type: Literal['full', 'parallel']='full', pointmap_image_size: int=74, pointmap_patch_size: int=2, pointmap_channels: int=3, pointmap_noisy_dim: int=768, pointmap_cond_dim: int=768, pointmap_hidden_dim: int=1536, pointmap_dense_cond_source_size: int=518, pointmap_dense_cond_patch_size: int=14, pointmap_dense_cond_channels: int=4, pointmap_dense_cond_encoder_mode: Literal['patchify_mlp']='patchify_mlp', pointmap_max_views: int=6, pointmap_pos_embed_mode: Literal['none']='none', pointmap_condition_mode: Literal['dense_xyz_depth', 'latent_only']='dense_xyz_depth') -> None:
        super().__init__()
        inner_dim = num_attention_heads * attention_head_dim
        if pointmap_hidden_dim != inner_dim:
            raise ValueError(f'TwinReconC joint attention requires equal geometry/pointmap hidden dims, got {inner_dim} and {pointmap_hidden_dim}.')
        if pointmap_pos_embed_mode != 'none':
            raise ValueError("TwinRecon only supports pointmap_pos_embed_mode='none'.")
        self.inner_dim = inner_dim
        self.num_attention_heads = num_attention_heads
        self.attention_head_dim = attention_head_dim
        self.geometry = TwinReconCGeometryBranch(patch_size=patch_size, dim=inner_dim, attention_head_dim=attention_head_dim, in_channels=in_channels, out_channels=out_channels, image_dim=image_dim, image_dim_2=image_dim_2, freq_dim=freq_dim, norm_type=geometry_norm_type, eps=eps, max_seq_len_1d=max_seq_len_1d, rope_theta=rope_theta, rope_percentage=rope_percentage, use_rope4d=use_rope4d, rope_4d_xyz_percentage=rope_4d_xyz_percentage, position_multiplier=position_multiplier, image_pos_embed_num_classes=image_pos_embed_num_classes, num_classes=num_classes, cross_attention_type=geometry_cross_attention_type)
        self.pointmap = TwinReconCPointmapBranch(dim=inner_dim, image_dim=image_dim, image_dim_2=image_dim_2, freq_dim=freq_dim, norm_type=pointmap_norm_type, eps=eps, image_pos_embed_num_classes=pointmap_image_pos_embed_num_classes, num_classes=num_classes, image_size=pointmap_image_size, patch_size=pointmap_patch_size, channels=pointmap_channels, noisy_dim=pointmap_noisy_dim, cond_dim=pointmap_cond_dim, dense_cond_source_size=pointmap_dense_cond_source_size, dense_cond_patch_size=pointmap_dense_cond_patch_size, dense_cond_channels=pointmap_dense_cond_channels, dense_cond_encoder_mode=pointmap_dense_cond_encoder_mode, condition_mode=pointmap_condition_mode, max_views=pointmap_max_views)
        self.blocks = nn.ModuleList([TwinReconCJointBlock(inner_dim, num_attention_heads, geometry_ffn_dim=geometry_ffn_dim, pointmap_ffn_dim=pointmap_ffn_dim, geometry_norm_type=geometry_norm_type, pointmap_norm_type=pointmap_norm_type, qk_norm=qk_norm, cross_attn_norm=cross_attn_norm, eps=eps, ffn_type=ffn_type, geometry_cross_attention_type=geometry_cross_attention_type) for _ in range(num_layers)])
        self.gradient_checkpointing = False
        self.init_weights()

    @staticmethod
    def _init_norm(module: nn.Module) -> None:
        if hasattr(module, 'weight') and module.weight is not None:
            nn.init.ones_(module.weight)
        if hasattr(module, 'bias') and module.bias is not None:
            nn.init.zeros_(module.bias)

    @classmethod
    def _basic_init(cls, module: nn.Module) -> None:
        if module.__class__.__name__ in {'LayerNorm', 'FP32LayerNorm', 'RMSNorm'}:
            cls._init_norm(module)
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def init_weights(self, buffer_device=None) -> None:
        self.apply(self._basic_init)
        nn.init.xavier_uniform_(self.geometry.patch_embedding.weight)
        nn.init.zeros_(self.geometry.patch_embedding.bias)
        nn.init.zeros_(self.geometry.condition_embedder.time_proj.weight)
        nn.init.zeros_(self.geometry.condition_embedder.time_proj.bias)
        if self.geometry.condition_embedder.image_embedder.pos_embed is not None:
            nn.init.zeros_(self.geometry.condition_embedder.image_embedder.pos_embed.weight)
        nn.init.zeros_(self.geometry.scale_shift_table)
        nn.init.zeros_(self.geometry.proj_out.weight)
        nn.init.zeros_(self.geometry.proj_out.bias)
        for block in self.blocks:
            nn.init.zeros_(block.geometry.scale_shift_table)
            nn.init.normal_(block.pointmap.scale_shift_table, std=1.0 / self.inner_dim ** 0.5)
        pointmap = self.pointmap
        nn.init.xavier_uniform_(pointmap.pointmap_patch_embedding.weight)
        nn.init.zeros_(pointmap.pointmap_patch_embedding.bias)
        nn.init.normal_(pointmap.pointmap_view_embed, std=1.0 / self.inner_dim ** 0.5)
        nn.init.normal_(pointmap.pointmap_noisy_stream_embed, std=1.0 / pointmap.noisy_dim ** 0.5)
        nn.init.normal_(pointmap.pointmap_cond_stream_embed, std=1.0 / pointmap.cond_dim ** 0.5)
        nn.init.zeros_(pointmap.pointmap_pos_embed)
        nn.init.normal_(pointmap.pointmap_scale_shift_table, std=1.0 / self.inner_dim ** 0.5)
        nn.init.xavier_uniform_(pointmap.pointmap_proj_out.weight)
        nn.init.zeros_(pointmap.pointmap_proj_out.bias)
        nn.init.zeros_(pointmap.condition_embedder.time_proj.weight)
        nn.init.zeros_(pointmap.condition_embedder.time_proj.bias)
        if pointmap.condition_embedder.image_embedder.pos_embed is not None:
            nn.init.zeros_(pointmap.condition_embedder.image_embedder.pos_embed.weight)
        position_device = torch.device(buffer_device) if buffer_device is not None else self.geometry.patch_embedding.weight.device
        self.geometry.reset_position_embedding(position_device)
        for module in self.modules():
            if hasattr(module, 'lora_A'):
                nn.init.normal_(module.lora_A['default'].weight, std=1.0 / 32)
            if hasattr(module, 'lora_B'):
                nn.init.zeros_(module.lora_B['default'].weight)

    def _embed_geometry(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, dict[str, Any]]:
        flattened = hidden_states.ndim == 3
        if flattened:
            resolution = round(hidden_states.shape[1] ** (1.0 / 3.0))
            if resolution ** 3 != hidden_states.shape[1]:
                raise ValueError(f'Flattened geometry must contain a cubic token grid, got {hidden_states.shape[1]} tokens.')
            hidden_states = hidden_states.permute(0, 2, 1).reshape(hidden_states.shape[0], hidden_states.shape[-1], resolution, resolution, resolution)
        (batch_size, _, depth, height, width) = hidden_states.shape
        (patch_depth, patch_height, patch_width) = self.geometry.patch_size
        states = self.geometry.patch_embedding(hidden_states).flatten(2).transpose(1, 2)
        if self.geometry.pos_embed is None:
            raise RuntimeError('Geometry RoPE was not initialized.')
        if states.shape[1] != self.geometry.pos_embed.shape[2]:
            raise ValueError(f'Geometry token count does not match the fixed latent RoPE grid: {states.shape[1]} vs {self.geometry.pos_embed.shape[2]}.')
        return (states, {'flattened': flattened, 'batch_size': batch_size, 'post_depth': depth // patch_depth, 'post_height': height // patch_height, 'post_width': width // patch_width, 'patch_depth': patch_depth, 'patch_height': patch_height, 'patch_width': patch_width})

    def _project_geometry(self, states: torch.Tensor, temb: torch.Tensor, shape: dict[str, Any]) -> torch.Tensor:
        (shift, scale) = (self.geometry.scale_shift_table + temb.unsqueeze(1)).chunk(2, dim=1)
        states = (self.geometry.norm_out(states.float()) * (1 + scale) + shift).type_as(states)
        states = self.geometry.proj_out(states)
        states = states.reshape(shape['batch_size'], shape['post_depth'], shape['post_height'], shape['post_width'], shape['patch_depth'], shape['patch_height'], shape['patch_width'], -1)
        states = states.permute(0, 7, 1, 4, 2, 5, 3, 6)
        output = states.flatten(6, 7).flatten(4, 5).flatten(2, 3)
        if shape['flattened']:
            output = output.flatten(2).transpose(1, 2)
        return output

    def forward(self, hidden_states: torch.Tensor, timestep: torch.Tensor, dino_tokens_raw: torch.Tensor, *, pointmap_hidden_states: torch.Tensor, pointmap_timestep: Optional[torch.Tensor]=None, vggt_tokens_raw: torch.Tensor, vggt_dense_raw: Optional[torch.Tensor]=None, geometry_dino_tokens_raw: Optional[torch.Tensor]=None, geometry_vggt_tokens_raw: Optional[torch.Tensor]=None, encoder_hidden_states_indices: Optional[torch.Tensor]=None, spatial_coords: Optional[torch.Tensor]=None, class_labels: Optional[torch.Tensor]=None, clean_hidden_states: Optional[torch.Tensor]=None, return_dict: bool=True, attention_kwargs: Optional[Dict[str, Any]]=None) -> Union[tuple[torch.Tensor, torch.Tensor], TwinReconCModelOutput]:
        del spatial_coords, clean_hidden_states
        if pointmap_hidden_states is None:
            raise ValueError('TwinReconC requires pointmap_hidden_states on every step.')
        if pointmap_timestep is None:
            pointmap_timestep = timestep
        if not torch.equal(pointmap_timestep, timestep):
            raise ValueError('TwinRecon requires one synchronized branch timestep.')
        lora_scale = 1.0
        if attention_kwargs is not None:
            lora_scale = float(attention_kwargs.get('scale', 1.0))
        if USE_PEFT_BACKEND:
            scale_lora_layers(self, lora_scale)
        (geometry_states, geometry_shape) = self._embed_geometry(hidden_states)
        if geometry_dino_tokens_raw is None:
            geometry_dino_tokens_raw = dino_tokens_raw
        if geometry_vggt_tokens_raw is None:
            geometry_vggt_tokens_raw = vggt_tokens_raw
        (geometry_temb, geometry_block_temb, geometry_condition, _) = self.geometry.condition_embedder(timestep, geometry_dino_tokens_raw, geometry_vggt_tokens_raw, encoder_hidden_states_indices, class_labels)
        geometry_block_temb = geometry_block_temb.unflatten(1, (6, -1))
        condition_assets = self.pointmap.prepare_condition_assets(dino_tokens_raw, vggt_tokens_raw, vggt_dense_raw, encoder_hidden_states_indices)
        pointmap_condition = self.pointmap.build_condition_tokens(condition_assets)
        (pointmap_states, pointmap_shape) = self.pointmap.embed_pointmaps(pointmap_hidden_states, pointmap_condition)
        (pointmap_output_temb, pointmap_block_temb) = self.pointmap.embed_timestep(pointmap_timestep, pointmap_states, class_labels)
        rotary_emb = self.geometry.pos_embed.to(geometry_states.device)
        for block in self.blocks:
            (geometry_states, pointmap_states) = block(geometry_states, pointmap_states, geometry_condition, geometry_block_temb, pointmap_block_temb, geometry_rotary_emb=rotary_emb)
        geometry_sample = self._project_geometry(geometry_states, geometry_temb, geometry_shape)
        pointmap_sample = self.pointmap.project_output(pointmap_states, pointmap_output_temb, pointmap_shape)
        if USE_PEFT_BACKEND:
            unscale_lora_layers(self, lora_scale)
        if not return_dict:
            return (geometry_sample, pointmap_sample)
        num_tokens = geometry_states.numel() // geometry_states.shape[-1]
        num_tokens += pointmap_states.numel() // pointmap_states.shape[-1]
        num_flops = max(1, int(num_tokens * self.inner_dim * 6 * len(self.blocks)))
        return TwinReconCModelOutput(sample=geometry_sample, pointmap_sample=pointmap_sample, num_tokens=num_tokens, num_flops=num_flops, weighting=None)
