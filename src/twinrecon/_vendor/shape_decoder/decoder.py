from __future__ import annotations

from typing import *

import torch, torch.nn as nn

from .blocks import DiTBlock

from typing import Optional

from diffusers.models.normalization import LayerNorm

class Tripo2Decoder(nn.Module):

    def __init__(self, in_channels: int=3, out_channels: int=1, dim: int=512, num_attention_heads: int=8, num_layers: int=16, grad_type: str='analytical', grad_interval: float=0.001, qk_norm: bool=False):
        super().__init__()
        if grad_type not in ['numerical', 'analytical']:
            raise ValueError(f"grad_type must be one of ['numerical', 'analytical']")
        self.grad_type = grad_type
        self.grad_interval = grad_interval
        self.blocks = nn.ModuleList([DiTBlock(dim=dim, num_attention_heads=num_attention_heads, use_self_attention=True, self_attention_norm_type='fp32_layer_norm', use_cross_attention=False, use_cross_attention_2=False, activation_fn='gelu', norm_type='fp32_layer_norm', norm_eps=1e-05, qk_norm=qk_norm, qkv_bias=False, in_vae=True) for _ in range(num_layers)] + [DiTBlock(dim=dim, num_attention_heads=num_attention_heads, use_self_attention=False, use_cross_attention=True, cross_attention_dim=dim, cross_attention_norm_type='layer_norm', activation_fn='gelu', norm_type='fp32_layer_norm', norm_eps=1e-05, qk_norm=qk_norm, qkv_bias=False, in_vae=True)])
        self.proj_query = nn.Linear(in_channels, dim, bias=True)
        self.norm_out = LayerNorm(dim)
        self.proj_out = nn.Linear(dim, out_channels, bias=True)

    def query_geometry(self, model_fn: callable, queries: torch.Tensor, sample: torch.Tensor, grad: bool=False):
        logits = model_fn(queries, sample)
        if grad:
            with torch.autocast(device_type='cuda', dtype=torch.float32):
                if self.grad_type == 'numerical':
                    interval = self.grad_interval
                    grad_value = []
                    for offset in [(interval, 0, 0), (0, interval, 0), (0, 0, interval)]:
                        offset_tensor = torch.tensor(offset, device=queries.device)[None, :]
                        res_p = model_fn(queries + offset_tensor, sample)[..., 0]
                        res_n = model_fn(queries - offset_tensor, sample)[..., 0]
                        grad_value.append((res_p - res_n) / (2 * interval))
                    grad_value = torch.stack(grad_value, dim=-1)
                else:
                    queries_d = torch.clone(queries)
                    queries_d.requires_grad = True
                    with torch.enable_grad():
                        res_d = model_fn(queries_d, sample)
                        grad_value = torch.autograd.grad(res_d, [queries_d], grad_outputs=torch.ones_like(res_d), create_graph=self.training)[0]
        else:
            grad_value = None
        return (logits, grad_value)

    def forward(self, sample: torch.Tensor, queries: torch.Tensor, kv_cache: Optional[torch.Tensor]=None):
        if kv_cache is None:
            hidden_states = sample
            for (_, block) in enumerate(self.blocks[:-1]):
                hidden_states = block(hidden_states)
            kv_cache = hidden_states

        def query_fn(q, kv):
            q = self.proj_query(q)
            l = self.blocks[-1](q, encoder_hidden_states=kv)
            return self.proj_out(self.norm_out(l))
        (logits, grad) = self.query_geometry(query_fn, queries, kv_cache, grad=self.training)
        return (logits, kv_cache)
