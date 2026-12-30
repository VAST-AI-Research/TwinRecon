# Copyright 2024 HunyuanDiT Authors, Qixun Wang and The HuggingFace Team. All rights reserved.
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

from typing import *

import torch.utils.checkpoint

from typing import Any, Dict, Optional

from .attention import Tripo2AttnProcessor2_0

from torch import nn

from diffusers.models.normalization import FP32LayerNorm

from diffusers.models.attention import FeedForward

from diffusers.models.attention_processor import Attention

from diffusers.utils.torch_utils import maybe_allow_in_graph

@maybe_allow_in_graph
class DiTBlock(nn.Module):
    """
    Transformer block used in Hunyuan-DiT model (https://github.com/Tencent/HunyuanDiT). Allow skip connection and
    QKNorm

    Parameters:
        dim (`int`):
            The number of channels in the input and output.
        num_attention_heads (`int`):
            The number of headsto use for multi-head attention.
        cross_attention_dim (`int`,*optional*):
            The size of the encoder_hidden_states vector for cross attention.
        dropout(`float`, *optional*, defaults to 0.0):
            The dropout probability to use.
        activation_fn (`str`,*optional*, defaults to `"geglu"`):
            Activation function to be used in feed-forward. .
        norm_elementwise_affine (`bool`, *optional*, defaults to `True`):
            Whether to use learnable elementwise affine parameters for normalization.
        norm_eps (`float`, *optional*, defaults to 1e-6):
            A small constant added to the denominator in normalization layers to prevent division by zero.
        final_dropout (`bool` *optional*, defaults to False):
            Whether to apply a final dropout after the last feed-forward layer.
        ff_inner_dim (`int`, *optional*):
            The size of the hidden layer in the feed-forward block. Defaults to `None`.
        ff_bias (`bool`, *optional*, defaults to `True`):
            Whether to use bias in the feed-forward block.
        skip (`bool`, *optional*, defaults to `False`):
            Whether to use skip connection. Defaults to `False` for down-blocks and mid-blocks.
        qk_norm (`bool`, *optional*, defaults to `True`):
            Whether to use normalization in QK calculation. Defaults to `True`.
    """

    def __init__(self, dim: int, num_attention_heads: int, use_self_attention: bool=True, use_cross_attention: bool=False, self_attention_norm_type: Optional[str]=None, cross_attention_dim: Optional[int]=None, cross_attention_norm_type: Optional[str]='fp32_layer_norm', use_cross_attention_2: bool=False, cross_attention_2_dim: Optional[int]=None, cross_attention_2_norm_type: Optional[str]=None, cross_attention_parallel: bool=True, additional_cross_attention_parallel: bool=True, dropout=0.0, activation_fn: str='gelu', norm_type: str='fp32_layer_norm', norm_elementwise_affine: bool=True, norm_eps: float=1e-05, final_dropout: bool=False, ff_inner_dim: Optional[int]=None, ff_bias: bool=True, skip: bool=False, skip_concat_front: bool=False, skip_norm_last: bool=False, qk_norm: bool=True, qkv_bias: bool=True, in_vae: bool=False, use_moe: bool=False, num_experts: int=3, num_experts_per_tok: int=1, n_shared_experts: int=1, pretraining_tp: int=1, mlp_ratio: int=4, extend_ffn: bool=False):
        super().__init__()
        self.use_self_attention = use_self_attention
        self.use_cross_attention = use_cross_attention
        self.use_cross_attention_2 = use_cross_attention_2
        self.cross_attention_parallel = cross_attention_parallel
        self.additional_cross_attention_parallel = additional_cross_attention_parallel
        self.skip_concat_front = skip_concat_front
        self.skip_norm_last = skip_norm_last
        self.dim = dim
        self.num_attention_heads = num_attention_heads
        self.norm_eps = norm_eps
        self.norm_elementwise_affine = norm_elementwise_affine
        self.qk_norm = qk_norm
        self.qkv_bias = qkv_bias
        self.gradient_checkpointing = False
        self.in_vae = in_vae
        self.use_moe = use_moe
        self.extend_ffn = extend_ffn
        if use_self_attention:
            if self_attention_norm_type == 'fp32_layer_norm' or self_attention_norm_type is None:
                self.norm1 = FP32LayerNorm(dim, norm_eps, norm_elementwise_affine)
            else:
                raise NotImplementedError
            self.attn1 = Attention(query_dim=dim, cross_attention_dim=None, dim_head=dim // num_attention_heads, heads=num_attention_heads, qk_norm='layer_norm' if qk_norm else None, eps=1e-06, bias=qkv_bias, processor=Tripo2AttnProcessor2_0())
        if use_cross_attention:
            assert cross_attention_dim is not None
            self.norm2 = FP32LayerNorm(dim, norm_eps, norm_elementwise_affine)
            self.attn2 = Attention(query_dim=dim, cross_attention_dim=cross_attention_dim, dim_head=dim // num_attention_heads, heads=num_attention_heads, qk_norm='layer_norm' if qk_norm else None, cross_attention_norm=cross_attention_norm_type, eps=1e-06, bias=qkv_bias, processor=Tripo2AttnProcessor2_0())
        if use_cross_attention_2:
            assert cross_attention_2_dim is not None
            self.norm2_2 = FP32LayerNorm(dim, norm_eps, norm_elementwise_affine)
            self.attn2_2 = Attention(query_dim=dim, cross_attention_dim=cross_attention_2_dim, dim_head=dim // num_attention_heads, heads=num_attention_heads, qk_norm='layer_norm' if qk_norm else None, cross_attention_norm=cross_attention_2_norm_type, eps=1e-06, bias=qkv_bias, processor=Tripo2AttnProcessor2_0())
        self.additional_cross_attention = nn.ModuleDict()
        self.additional_norm = nn.ModuleDict()
        self.norm3 = FP32LayerNorm(dim, norm_eps, norm_elementwise_affine)
        self.ff = FeedForward(dim, dropout=dropout, activation_fn=activation_fn, final_dropout=final_dropout, inner_dim=ff_inner_dim, bias=ff_bias)
        if not self.in_vae and self.extend_ffn:
            self.ff_2 = FeedForward(dim, dropout=dropout, activation_fn=activation_fn, final_dropout=final_dropout, inner_dim=ff_inner_dim, bias=ff_bias)
        if skip:
            self.skip_norm = FP32LayerNorm(dim, norm_eps, elementwise_affine=True)
            self.skip_linear = nn.Linear(2 * dim, dim)
        else:
            self.skip_linear = None
        self._chunk_size = None
        self._chunk_dim = 0

    def add_additional_cross_attention(self, name, cross_attention_dim, cross_attention_norm_type=None):
        assert cross_attention_dim is not None
        norm = FP32LayerNorm(self.dim, self.norm_eps, self.norm_elementwise_affine)
        attn = Attention(query_dim=self.dim, cross_attention_dim=cross_attention_dim, dim_head=self.dim // self.num_attention_heads, heads=self.num_attention_heads, qk_norm='layer_norm' if self.qk_norm else None, cross_attention_norm=cross_attention_norm_type, eps=1e-06, bias=self.qkv_bias, processor=Tripo2AttnProcessor2_0())
        self.additional_cross_attention[name] = attn
        self.additional_norm[name] = norm

    def set_chunk_feed_forward(self, chunk_size: Optional[int], dim: int=0):
        self._chunk_size = chunk_size
        self._chunk_dim = dim

    def _set_gradient_checkpointing(self, module, value: bool=False):
        if hasattr(module, 'gradient_checkpointing'):
            module.gradient_checkpointing = value

    def _forward_cross_attention(self, hidden_states, cross_attentions: List[Dict[str, Any]], image_rotary_emb: Optional[torch.Tensor]=None, attention_kwargs: Optional[Dict[str, Any]]=None, parallel: bool=False):
        attention_kwargs = attention_kwargs or {}
        if parallel:
            attn_hidden_states = [cross_attention['weight'] * cross_attention['module'](cross_attention['norm'](hidden_states), cross_attention['encoder_hidden_states'], image_rotary_emb=image_rotary_emb, **attention_kwargs) for cross_attention in cross_attentions]
            hidden_states = hidden_states + sum(attn_hidden_states)
        else:
            for cross_attention in cross_attentions:
                attn_hidden_states = cross_attention['weight'] * cross_attention['module'](cross_attention['norm'](hidden_states), cross_attention['encoder_hidden_states'], image_rotary_emb=image_rotary_emb, **attention_kwargs)
                hidden_states = hidden_states + attn_hidden_states
        return hidden_states

    def _build_cross_attenion_kwargs(self, name, encoder_hidden_states, weight=1.0):
        if name == 'attn2':
            kwargs = {'module': self.attn2, 'weight': weight, 'norm': self.norm2}
        elif name == 'attn2_2':
            kwargs = {'module': self.attn2_2, 'weight': weight, 'norm': self.norm2_2}
        else:
            kwargs = {'module': self.additional_cross_attention[name], 'weight': weight, 'norm': self.additional_norm[name]}
        kwargs['encoder_hidden_states'] = encoder_hidden_states
        kwargs['name'] = name
        return kwargs

    def _forward(self, hidden_states: torch.Tensor, encoder_hidden_states: Optional[torch.Tensor]=None, encoder_hidden_states_2: Optional[torch.Tensor]=None, temb: Optional[torch.Tensor]=None, image_rotary_emb: Optional[torch.Tensor]=None, skip: Optional[torch.Tensor]=None, attention_kwargs: Optional[Dict[str, Any]]=None, additional_cross_attention_kwargs: Optional[Dict[str, Any]]=None) -> torch.Tensor:
        attention_kwargs = attention_kwargs or {}
        if self.skip_linear is not None:
            cat = torch.cat([skip, hidden_states] if self.skip_concat_front else [hidden_states, skip], dim=-1)
            if self.skip_norm_last:
                hidden_states = self.skip_linear(cat)
                hidden_states = self.skip_norm(hidden_states)
            else:
                cat = self.skip_norm(cat)
                hidden_states = self.skip_linear(cat)
        if self.use_self_attention:
            norm_hidden_states = self.norm1(hidden_states)
            attn_output = self.attn1(norm_hidden_states, image_rotary_emb=image_rotary_emb, **attention_kwargs)
            hidden_states = hidden_states + attn_output
        if self.cross_attention_parallel and self.additional_cross_attention_parallel:
            hidden_states = self._forward_cross_attention(hidden_states, ([self._build_cross_attenion_kwargs('attn2', encoder_hidden_states)] if self.use_cross_attention else []) + ([self._build_cross_attenion_kwargs('attn2_2', encoder_hidden_states_2)] if self.use_cross_attention_2 else []) + ([self._build_cross_attenion_kwargs(name, value['encoder_hidden_states'], value['weight']) for (name, value) in additional_cross_attention_kwargs.items()] if additional_cross_attention_kwargs is not None else []), image_rotary_emb=image_rotary_emb, attention_kwargs=attention_kwargs, parallel=self.cross_attention_parallel and self.additional_cross_attention_parallel)
        else:
            hidden_states = self._forward_cross_attention(hidden_states, ([self._build_cross_attenion_kwargs('attn2', encoder_hidden_states)] if self.use_cross_attention else []) + ([self._build_cross_attenion_kwargs('attn2_2', encoder_hidden_states_2)] if self.use_cross_attention_2 else []), image_rotary_emb=image_rotary_emb, attention_kwargs=attention_kwargs, parallel=self.cross_attention_parallel)
            if additional_cross_attention_kwargs is not None:
                hidden_states = self._forward_cross_attention(hidden_states, [self._build_cross_attenion_kwargs(name, value['encoder_hidden_states'], value['weight']) for (name, value) in additional_cross_attention_kwargs.items()], image_rotary_emb=image_rotary_emb, attention_kwargs=attention_kwargs, parallel=self.additional_cross_attention_parallel)
        mlp_inputs = self.norm3(hidden_states)
        if not self.in_vae and self.extend_ffn:
            hidden_states = hidden_states + 0.5 * self.ff(mlp_inputs) + 0.5 * self.ff_2(mlp_inputs)
        else:
            hidden_states = hidden_states + self.ff(mlp_inputs)
        return hidden_states

    def forward(self, hidden_states: torch.Tensor, encoder_hidden_states: Optional[torch.Tensor]=None, encoder_hidden_states_2: Optional[torch.Tensor]=None, temb: Optional[torch.Tensor]=None, image_rotary_emb: Optional[torch.Tensor]=None, skip: Optional[torch.Tensor]=None, attention_kwargs: Optional[Dict[str, Any]]=None, additional_cross_attention_kwargs: Optional[Dict[str, Any]]=None) -> torch.Tensor:
        if self.gradient_checkpointing:
            return torch.utils.checkpoint.checkpoint(self._forward, hidden_states, encoder_hidden_states, encoder_hidden_states_2, temb, image_rotary_emb, skip, attention_kwargs, additional_cross_attention_kwargs, use_reentrant=False)
        else:
            return self._forward(hidden_states, encoder_hidden_states, encoder_hidden_states_2, temb, image_rotary_emb, skip, attention_kwargs, additional_cross_attention_kwargs)
