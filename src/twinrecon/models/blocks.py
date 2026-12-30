# Copyright 2025 The Wan Team and The HuggingFace Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Wan rotary application and block modulation adapted for TwinRecon's joint
# geometry and PointMap attention.

from __future__ import annotations

from typing import *

import torch, torch.nn.functional as F, torch.nn as nn

from typing import Optional, Literal

from twinrecon.models.layers import GLUMBConv3D, get_normalization_layer

from diffusers.models.attention import FeedForward
from diffusers.models.attention_processor import Attention
try:
    from diffusers.models.transformers.transformer_wan import WanAttnProcessor
except ImportError:
    from diffusers.models.transformers.transformer_wan import WanAttnProcessor2_0 as WanAttnProcessor

def _build_ffn(dim: int, ffn_dim: int, ffn_type: Literal['conv', 'linear']) -> nn.Module:
    if ffn_type == 'conv':
        return GLUMBConv3D(dim, inner_dim=ffn_dim, activation_fn='silu')
    if ffn_type == 'linear':
        return FeedForward(dim, inner_dim=ffn_dim, activation_fn='gelu-approximate')
    raise ValueError(f'Unsupported FFN type: {ffn_type!r}')

class TwinReconCGeometryBlock(nn.Module):
    """ReconViaGen v0.5-compatible geometry modules for one C block."""

    def __init__(self, dim: int, ffn_dim: int, num_heads: int, *, norm_type: str, qk_norm: str, cross_attn_norm: bool, eps: float, ffn_type: Literal['conv', 'linear'], cross_attention_type: Literal['full', 'parallel']) -> None:
        super().__init__()
        self.cross_attention_type = cross_attention_type
        self.norm1 = get_normalization_layer(dim, norm_type, eps, elementwise_affine=False)
        self.attn1 = Attention(query_dim=dim, heads=num_heads, kv_heads=num_heads, dim_head=dim // num_heads, qk_norm=qk_norm, eps=eps, bias=True, cross_attention_dim=None, out_bias=True)
        self.norm2 = get_normalization_layer(dim, norm_type, eps, elementwise_affine=True) if cross_attn_norm else nn.Identity()
        # Wan normalizes Q and K across heads before reshaping the projections.
        self.attn2 = Attention(
            query_dim=dim, heads=num_heads, kv_heads=num_heads, dim_head=dim // num_heads,
            qk_norm=qk_norm, eps=eps, bias=True, out_bias=True,
            processor=WanAttnProcessor() if qk_norm is not None else None,
        )
        self.norm3 = get_normalization_layer(dim, norm_type, eps, elementwise_affine=False)
        self.ffn = _build_ffn(dim, ffn_dim, ffn_type)
        self.scale_shift_table = nn.Parameter(torch.randn(1, 6, dim) / dim ** 0.5)

class TwinReconCPointmapBlock(nn.Module):
    """PointmapRecon v0.4.1-compatible no-RoPE modules for one C block."""

    def __init__(self, dim: int, ffn_dim: int, num_heads: int, *, norm_type: str, qk_norm: str, eps: float, ffn_type: Literal['conv', 'linear']) -> None:
        super().__init__()
        self.norm1 = get_normalization_layer(dim, norm_type, eps, elementwise_affine=True)
        self.attn1 = Attention(query_dim=dim, heads=num_heads, kv_heads=num_heads, dim_head=dim // num_heads, qk_norm=qk_norm, eps=eps, bias=True, cross_attention_dim=None, out_bias=True)
        self.norm3 = get_normalization_layer(dim, norm_type, eps, elementwise_affine=True)
        self.ffn = _build_ffn(dim, ffn_dim, ffn_type)
        self.scale_shift_table = nn.Parameter(torch.randn(1, 6, dim) / dim ** 0.5)

class TwinReconCJointBlock(nn.Module):
    """Joint self-attention with 3D RoPE on geometry Q/K only."""

    def __init__(self, dim: int, num_heads: int, *, geometry_ffn_dim: int, pointmap_ffn_dim: int, geometry_norm_type: str='rms_norm', pointmap_norm_type: str='rms_norm', qk_norm: str='rms_norm_across_heads', cross_attn_norm: bool=True, eps: float=1e-06, ffn_type: Literal['conv', 'linear']='linear', geometry_cross_attention_type: Literal['full', 'parallel']='full') -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f'Joint hidden dim must be divisible by heads, got {dim} and {num_heads}.')
        self.num_heads = num_heads
        self.geometry = TwinReconCGeometryBlock(dim, geometry_ffn_dim, num_heads, norm_type=geometry_norm_type, qk_norm=qk_norm, cross_attn_norm=cross_attn_norm, eps=eps, ffn_type=ffn_type, cross_attention_type=geometry_cross_attention_type)
        self.pointmap = TwinReconCPointmapBlock(dim, pointmap_ffn_dim, num_heads, norm_type=pointmap_norm_type, qk_norm=qk_norm, eps=eps, ffn_type=ffn_type)

    def _shape_qkv(self, value: torch.Tensor) -> torch.Tensor:
        return value.unflatten(2, (self.num_heads, -1)).transpose(1, 2)

    @staticmethod
    def _apply_rotary_emb(value: torch.Tensor, rotary_emb: torch.Tensor) -> torch.Tensor:
        complex_value = torch.view_as_complex(value.to(torch.float64).unflatten(3, (-1, 2)))
        rotated = torch.view_as_real(complex_value * rotary_emb).flatten(3, 4)
        return rotated.type_as(value)

    def _project_qkv(self, attention: Attention, hidden_states: torch.Tensor, rotary_emb: Optional[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        query = attention.to_q(hidden_states)
        key = attention.to_k(hidden_states)
        value = attention.to_v(hidden_states)
        if attention.norm_q is not None:
            query = attention.norm_q(query)
        if attention.norm_k is not None:
            key = attention.norm_k(key)
        query = self._shape_qkv(query)
        key = self._shape_qkv(key)
        value = self._shape_qkv(value)
        if rotary_emb is not None:
            query = self._apply_rotary_emb(query, rotary_emb)
            key = self._apply_rotary_emb(key, rotary_emb)
        return (query, key, value)

    @staticmethod
    def _modulate(norm: nn.Module, hidden_states: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return (norm(hidden_states.float()) * (1 + scale) + shift).type_as(hidden_states)

    def _geometry_cross_attention(self, hidden_states: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        norm_hidden = self.geometry.norm2(hidden_states.float()).type_as(hidden_states)
        if self.geometry.cross_attention_type == 'full':
            output = self.geometry.attn2(hidden_states=norm_hidden, encoder_hidden_states=condition)
        else:
            if condition.ndim != 4:
                raise ValueError(f'Parallel geometry cross-attention expects condition [B,V,T,D], got {tuple(condition.shape)}.')
            (batch_size, num_views) = condition.shape[:2]
            output = self.geometry.attn2(hidden_states=norm_hidden.repeat_interleave(num_views, dim=0), encoder_hidden_states=condition.flatten(0, 1))
            output = output.unflatten(0, (batch_size, num_views)).mean(dim=1)
        return hidden_states + output

    def forward(self, geometry_states: torch.Tensor, pointmap_states: torch.Tensor, geometry_condition: torch.Tensor, geometry_temb: torch.Tensor, pointmap_temb: torch.Tensor, geometry_rotary_emb: Optional[torch.Tensor]=None) -> tuple[torch.Tensor, torch.Tensor]:
        (geo_shift, geo_scale, geo_gate, geo_ff_shift, geo_ff_scale, geo_ff_gate) = (self.geometry.scale_shift_table + geometry_temb.float()).chunk(6, dim=1)
        (pm_shift, pm_scale, pm_gate, pm_ff_shift, pm_ff_scale, pm_ff_gate) = (self.pointmap.scale_shift_table + pointmap_temb.float()).chunk(6, dim=1)
        norm_geometry = self._modulate(self.geometry.norm1, geometry_states, geo_shift, geo_scale)
        norm_pointmap = self._modulate(self.pointmap.norm1, pointmap_states, pm_shift, pm_scale)
        (q_geo, k_geo, v_geo) = self._project_qkv(self.geometry.attn1, norm_geometry, geometry_rotary_emb)
        (q_pm, k_pm, v_pm) = self._project_qkv(self.pointmap.attn1, norm_pointmap, None)
        geometry_tokens = q_geo.shape[2]
        attention_output = F.scaled_dot_product_attention(torch.cat([q_geo, q_pm], dim=2), torch.cat([k_geo, k_pm], dim=2), torch.cat([v_geo, v_pm], dim=2), dropout_p=0.0, is_causal=False)
        geo_output = attention_output[:, :, :geometry_tokens]
        pm_output = attention_output[:, :, geometry_tokens:]
        geo_output = geo_output.transpose(1, 2).flatten(2, 3).type_as(geometry_states)
        pm_output = pm_output.transpose(1, 2).flatten(2, 3).type_as(pointmap_states)
        geo_output = self.geometry.attn1.to_out[1](self.geometry.attn1.to_out[0](geo_output))
        pm_output = self.pointmap.attn1.to_out[1](self.pointmap.attn1.to_out[0](pm_output))
        geometry_states = (geometry_states.float() + geo_output.float() * geo_gate).type_as(geometry_states)
        pointmap_states = (pointmap_states.float() + pm_output.float() * pm_gate).type_as(pointmap_states)
        geometry_states = self._geometry_cross_attention(geometry_states, geometry_condition)
        norm_geometry = self._modulate(self.geometry.norm3, geometry_states, geo_ff_shift, geo_ff_scale)
        norm_pointmap = self._modulate(self.pointmap.norm3, pointmap_states, pm_ff_shift, pm_ff_scale)
        geometry_states = (geometry_states.float() + self.geometry.ffn(norm_geometry).float() * geo_ff_gate).type_as(geometry_states)
        pointmap_states = (pointmap_states.float() + self.pointmap.ffn(norm_pointmap).float() * pm_ff_gate).type_as(pointmap_states)
        return (geometry_states, pointmap_states)
