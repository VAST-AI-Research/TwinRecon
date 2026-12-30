# Adapted from Diffusers' models/transformers/transformer_wan.py.
# TwinRecon adds multiview conditioning and partial rotary embeddings.
#
# Copyright 2025 The Wan Team and The HuggingFace Team. All rights reserved.
# Copyright 2024 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

from typing import Literal, Optional

import torch
from torch import nn
from diffusers.models.attention import FeedForward
from diffusers.models.embeddings import TimestepEmbedding, Timesteps, get_1d_rotary_pos_embed
from diffusers.models.normalization import FP32LayerNorm, RMSNorm
from einops import rearrange, repeat

def get_normalization_layer(dim: int, norm_type: str, eps: float=1e-06, elementwise_affine: bool=True):
    if norm_type == 'fp32_layer_norm':
        return FP32LayerNorm(dim, eps=eps, elementwise_affine=elementwise_affine)
    elif norm_type == 'layer_norm':
        return nn.LayerNorm(dim, eps=eps, elementwise_affine=elementwise_affine)
    elif norm_type == 'rms_norm':
        return RMSNorm(dim, eps=eps, elementwise_affine=elementwise_affine)
    else:
        raise ValueError(f'Unsupported normalization type: {norm_type}')

class MultiViewImageEmbedding(torch.nn.Module):
    """Project image tokens with optional learned view embeddings."""

    def __init__(self, in_features: int, out_features: int, pos_embed_num_classes=None, norm_type: str='fp32_layer_norm', mv_mode: str='concat'):
        super().__init__()
        self.mv_mode = mv_mode
        self.norm1 = get_normalization_layer(in_features, norm_type)
        self.ff = FeedForward(in_features, out_features, mult=1, activation_fn='gelu')
        self.norm2 = get_normalization_layer(out_features, norm_type)
        if pos_embed_num_classes is not None:
            self.pos_embed = nn.Embedding(pos_embed_num_classes, in_features)
        else:
            self.pos_embed = None

    def forward(self, encoder_hidden_states_image: torch.Tensor, encoder_hidden_states_indices: Optional[torch.Tensor]=None) -> torch.Tensor:
        multi_image = False
        batch_size = encoder_hidden_states_image.shape[0]
        if encoder_hidden_states_image.ndim == 4:
            multi_image = True
            encoder_hidden_states_image = rearrange(encoder_hidden_states_image, 'b n t d -> (b n) t d')
            if encoder_hidden_states_indices is not None:
                assert encoder_hidden_states_indices.ndim == 2
                encoder_hidden_states_indices = rearrange(encoder_hidden_states_indices, 'b n -> (b n)')
        if self.pos_embed is not None and encoder_hidden_states_indices is not None:
            encoder_hidden_states_image = encoder_hidden_states_image + self.pos_embed(encoder_hidden_states_indices)[:, None, :]
        hidden_states = self.norm1(encoder_hidden_states_image)
        hidden_states = self.ff(hidden_states)
        hidden_states = self.norm2(hidden_states)
        if multi_image:
            if self.mv_mode == 'concat':
                hidden_states = rearrange(hidden_states, '(b n) t d -> b (n t) d', b=batch_size)
            elif self.mv_mode == 'interleave':
                hidden_states = rearrange(hidden_states, '(b n) t d -> b n t d', b=batch_size)
            else:
                raise ValueError(f'Invalid mv mode: {self.mv_mode}')
        return hidden_states

def _rotary_axis_frequencies(dim: int, max_seq_len: int, theta: float, rope_percentage: float) -> torch.Tensor:
    rotary_dim = int(dim * rope_percentage / 2) * 2
    frequencies = get_1d_rotary_pos_embed(
        rotary_dim, max_seq_len, theta, use_real=False, freqs_dtype=torch.float64
    )
    unrotated = frequencies.new_ones((max_seq_len, (dim - rotary_dim) // 2))
    return torch.cat((frequencies, unrotated), dim=1)


class RotaryPosEmbed3D(nn.Module):

    def __init__(self, attention_head_dim: int, max_seq_len: int, theta: float=10000.0, rope_percentage: float=1.0):
        super().__init__()
        self.in_channels = 3
        self.attention_head_dim = attention_head_dim
        self.max_seq_len = max_seq_len
        h_dim = w_dim = 2 * (attention_head_dim // 6)
        t_dim = attention_head_dim - h_dim - w_dim
        freqs = []
        for dim in [t_dim, h_dim, w_dim]:
            freq = _rotary_axis_frequencies(dim, max_seq_len, theta, rope_percentage)
            freqs.append(freq)
        freqs = torch.cat(freqs, dim=1)
        self.register_buffer('freqs', freqs, persistent=False)

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        (N, dim) = positions.shape
        assert dim == self.in_channels
        freqs = self.freqs.split_with_sizes([self.attention_head_dim // 2 - 2 * (self.attention_head_dim // 6), self.attention_head_dim // 6, self.attention_head_dim // 6], dim=1)
        freqs_f = freqs[0][positions[:, 0]]
        freqs_h = freqs[1][positions[:, 1]]
        freqs_w = freqs[2][positions[:, 2]]
        rope_embed = torch.cat([freqs_f, freqs_h, freqs_w], dim=-1)
        return rope_embed

class RotaryPosEmbed4D(nn.Module):

    def __init__(self, attention_head_dim: int, max_seq_len: int, theta: float=10000.0, rope_percentage: float=1.0, xyz_percentage: float=1.0):
        super().__init__()
        self.in_channels = 3
        self.attention_head_dim = attention_head_dim
        self.max_seq_len = max_seq_len
        assert xyz_percentage < 1
        self.attention_head_dim_xyz = int(attention_head_dim * xyz_percentage / 6) * 2
        h_dim = w_dim = z_dim = self.attention_head_dim_xyz
        self.attention_head_dim_t = attention_head_dim - h_dim - w_dim - z_dim
        t_dim = self.attention_head_dim_t
        freqs = []
        for dim in [t_dim, h_dim, w_dim, z_dim]:
            freq = _rotary_axis_frequencies(dim, max_seq_len, theta, rope_percentage)
            freqs.append(freq)
        freqs = torch.cat(freqs, dim=1)
        self.register_buffer('freqs', freqs, persistent=False)

    def forward(self, positions: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        (N, dim) = positions.shape
        assert dim == self.in_channels
        assert indices.shape[0] == N and indices.shape[1] == 1
        freqs = self.freqs.split_with_sizes([self.attention_head_dim_t // 2, self.attention_head_dim_xyz // 2, self.attention_head_dim_xyz // 2, self.attention_head_dim_xyz // 2], dim=1)
        freqs_t = freqs[0][indices[:, 0]]
        freqs_h = freqs[1][positions[:, 0]]
        freqs_w = freqs[2][positions[:, 1]]
        freqs_z = freqs[3][positions[:, 2]]
        rope_embed = torch.cat([freqs_t, freqs_h, freqs_w, freqs_z], dim=-1)
        return rope_embed

class GLUMBConv3D(nn.Module):

    def __init__(self, dim: int, dim_out: Optional[int]=None, mult: int=4, activation_fn: str='silu', inner_dim=None) -> None:
        super().__init__()
        if inner_dim is None:
            inner_dim = int(dim * mult)
        dim_out = dim_out if dim_out is not None else dim
        if activation_fn == 'silu':
            act_fn = nn.SiLU()
        self.conv_inverted = nn.Conv3d(dim, inner_dim * 2, 1, 1, 0)
        self.conv_depth = nn.Conv3d(inner_dim * 2, inner_dim * 2, 3, 1, 1, groups=inner_dim * 2)
        self.conv_point = nn.Conv3d(inner_dim, dim_out, 1, 1, 0, bias=False)
        self.act_fn = act_fn

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        (B, N, C) = hidden_states.shape
        size = int(round(N ** (1 / 3)))
        hidden_states = hidden_states.permute(0, 2, 1).unflatten(-1, (size, size, size))
        hidden_states = self.conv_inverted(hidden_states)
        hidden_states = self.act_fn(hidden_states)
        hidden_states = self.conv_depth(hidden_states)
        (hidden_states, gate) = torch.chunk(hidden_states, 2, dim=1)
        hidden_states = hidden_states * self.act_fn(gate)
        hidden_states = self.conv_point(hidden_states)
        hidden_states = hidden_states.flatten(2).permute(0, 2, 1)
        return hidden_states

class TimeAndViewConditionEmbedding(nn.Module):
    """Embed denoising time and fuse image features across views."""

    def __init__(self, dim: int, time_freq_dim: int, time_proj_dim: int, image_embed_dim: int, image_embed_dim_2: Optional[int]=None, image_embed_dim_3: Optional[int]=None, image_pos_embed_num_classes: Optional[int]=None, image_pos_embed_num_classes_2: Optional[int]=None, image_pos_embed_num_classes_3: Optional[int]=None, num_classes: Optional[int]=None, norm_type: str='fp32_layer_norm', mv_mode: str='concat', use_auxiliary_gate: bool=False, use_vggt_gate: bool=False, aux_view_gate_init: float=0.0001, vggt_gate_init: float=0.0001, view_embed_init: str='normal', view_embed_std: float=0.02, condition_pos_embed: Literal['none', 'view_index']='view_index', condition_norm_out: bool=True, condition_use_auxiliary_tokens: bool=True, condition_use_view_type_embed: bool=False):
        super().__init__()
        self.mv_mode = mv_mode
        self.timesteps_proj = Timesteps(num_channels=time_freq_dim, flip_sin_to_cos=True, downscale_freq_shift=0)
        self.time_embedder = TimestepEmbedding(in_channels=time_freq_dim, time_embed_dim=dim)
        self.act_fn = nn.SiLU()
        self.time_proj = nn.Linear(dim, time_proj_dim)
        self.image_embedder = MultiViewImageEmbedding(image_embed_dim, dim, pos_embed_num_classes=image_pos_embed_num_classes, norm_type=norm_type, mv_mode='interleave')
        self.class_embedder = None
        if num_classes is not None:
            self.class_embedder = nn.Embedding(num_classes, dim)
        self.image_embedder_2 = None
        self.block_proj = None
        if image_embed_dim_2 is not None:
            self.image_embedder_2 = MultiViewImageEmbedding(image_embed_dim_2, dim, pos_embed_num_classes=image_pos_embed_num_classes_2, norm_type=norm_type, mv_mode='interleave')
            self.block_proj = nn.ModuleList([nn.Sequential(nn.Linear(dim * 2, dim, bias=True), nn.ReLU()) for _ in range(4)])
        self.image_embedder_3 = None
        if image_embed_dim_3 is not None:
            self.image_embedder_3 = MultiViewImageEmbedding(image_embed_dim_3, dim, pos_embed_num_classes=image_pos_embed_num_classes_3, norm_type=norm_type, mv_mode='interleave')
        self.norm_out = get_normalization_layer(dim, norm_type) if condition_norm_out else nn.Identity()
        self.condition_pos_embed = condition_pos_embed
        self.condition_use_auxiliary_tokens = condition_use_auxiliary_tokens
        self.condition_use_view_type_embed = condition_use_view_type_embed
        self._aux_view_gate_init = aux_view_gate_init
        self._vggt_gate_init = vggt_gate_init
        self._view_embed_init = view_embed_init
        self._view_embed_std = view_embed_std
        self.aux_view_gate = nn.Parameter(torch.empty(dim)) if use_auxiliary_gate else None
        self.vggt_gate = nn.Parameter(torch.empty(dim)) if use_vggt_gate and image_embed_dim_2 is not None else None
        self.view_type_embed = nn.Embedding(2, dim) if condition_use_view_type_embed else None
        self.reset_parameters()

    def reset_parameters(self):
        """Reset parameters whose initialization is specific to ReconViaGen."""
        if self.aux_view_gate is not None:
            nn.init.constant_(self.aux_view_gate, self._aux_view_gate_init)
        if self.vggt_gate is not None:
            nn.init.constant_(self.vggt_gate, self._vggt_gate_init)
        if self.view_type_embed is not None:
            self._init_view_type_embed()

    def _init_view_type_embed(self):
        """Initialize view_type_embed based on config."""
        if self._view_embed_init == 'normal':
            nn.init.normal_(self.view_type_embed.weight, std=self._view_embed_std)
        elif self._view_embed_init == 'reference_zero_aux_normal':
            nn.init.zeros_(self.view_type_embed.weight[:1])
            nn.init.normal_(self.view_type_embed.weight[1:], std=self._view_embed_std)
        elif self._view_embed_init == 'zero':
            nn.init.zeros_(self.view_type_embed.weight)
        else:
            raise ValueError(f'Unknown view_embed_init: {self._view_embed_init!r}')

    def forward(self, timestep: torch.Tensor, encoder_hidden_states: torch.Tensor, encoder_hidden_states_2: Optional[torch.Tensor]=None, encoder_hidden_states_indices: Optional[torch.Tensor]=None, class_labels: Optional[torch.Tensor]=None):
        timestep = self.timesteps_proj(timestep)
        time_embedder_dtype = next(iter(self.time_embedder.parameters())).dtype
        if timestep.dtype != time_embedder_dtype and time_embedder_dtype != torch.int8:
            timestep = timestep.to(time_embedder_dtype)
        temb = self.time_embedder(timestep).type_as(encoder_hidden_states)
        if class_labels is not None:
            assert self.class_embedder is not None
            class_embed = self.class_embedder(class_labels)
            if class_embed.ndim == 3:
                class_embed = class_embed.sum(dim=1)
            temb = temb + class_embed
        timestep_proj = self.time_proj(self.act_fn(temb))
        if not self.condition_use_auxiliary_tokens:
            encoder_hidden_states = encoder_hidden_states[:, :1]
            if encoder_hidden_states_2 is not None:
                encoder_hidden_states_2 = encoder_hidden_states_2[:, :, :1]
        if self.condition_pos_embed == 'view_index':
            encoder_hidden_states_indices = repeat(torch.arange(encoder_hidden_states.shape[1], device=encoder_hidden_states.device), 'n -> b n', b=encoder_hidden_states.shape[0])
        elif self.condition_pos_embed == 'none':
            encoder_hidden_states_indices = None
        else:
            raise ValueError(f'Unsupported condition_pos_embed: {self.condition_pos_embed!r}')
        encoder_hidden_states = self.image_embedder(encoder_hidden_states, encoder_hidden_states_indices)
        if self.view_type_embed is not None and encoder_hidden_states.ndim == 4:
            n_views = encoder_hidden_states.shape[1]
            view_type_ids = torch.zeros(n_views, device=encoder_hidden_states.device, dtype=torch.long)
            view_type_ids[1:] = 1
            encoder_hidden_states = encoder_hidden_states + self.view_type_embed(view_type_ids)[None, :, None, :]
        if encoder_hidden_states_2 is not None and self.image_embedder_2 is not None:
            (batch_size, l) = encoder_hidden_states_2.shape[:2]
            encoder_hidden_states_2 = self.image_embedder_2(rearrange(encoder_hidden_states_2, 'b l n t d -> (b l) n t d'), None)
            encoder_hidden_states_2 = rearrange(encoder_hidden_states_2, '(b l) n t d -> b l n t d', b=batch_size, l=l)
            cond = encoder_hidden_states
            for (i, x) in enumerate(torch.unbind(encoder_hidden_states_2, dim=1)):
                x = torch.cat([x, cond], dim=-1)
                x = self.block_proj[i](x)
                cond = x + encoder_hidden_states
            vggt_delta = cond - encoder_hidden_states
            if self.vggt_gate is not None:
                cond = encoder_hidden_states + vggt_delta * self.vggt_gate
        else:
            cond = encoder_hidden_states
        cond = self.norm_out(cond)
        if self.aux_view_gate is not None and cond.ndim == 4 and (cond.shape[1] > 1):
            cond = torch.cat([cond[:, :1], cond[:, 1:] * self.aux_view_gate], dim=1)
        if self.mv_mode == 'concat':
            cond = rearrange(cond, 'b n t d -> b (n t) d')
        elif self.mv_mode == 'interleave':
            pass
        else:
            raise ValueError(f'Invalid mv mode: {self.mv_mode}')
        return (temb, timestep_proj, cond, None)
