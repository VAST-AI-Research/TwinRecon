from __future__ import annotations

from typing import *

import torch, torch.nn as nn

from dataclasses import dataclass

from typing import Optional, Tuple, Literal

from twinrecon._vendor.vggt.models.vggt import VGGT

from einops import rearrange

from transformers import AutoModel
from safetensors.torch import load_file

@dataclass
class VGGTImageEncoderOutput:
    tokens: torch.Tensor
    pointmap_dense_cond: torch.Tensor | None = None

class DINOv2ImageEncoder(nn.Module):

    def __init__(self, model_name: Literal['facebook/dinov2-with-registers-large', 'facebook/dinov2-large'], return_the_nth_hidden_states: int=-1):
        super().__init__()
        self.dtype = torch.bfloat16
        self.model = AutoModel.from_pretrained(model_name, torch_dtype=self.dtype)
        self.model.requires_grad_(False)
        self.model.eval()
        # Compilation is opt-in at the pipeline boundary.
        DINOv2_INPUT_MEAN = torch.as_tensor([0.485, 0.456, 0.406], dtype=torch.float32)[None, :, None, None]
        DINOv2_INPUT_STD = torch.as_tensor([0.229, 0.224, 0.225], dtype=torch.float32)[None, :, None, None]
        self.register_buffer('DINOv2_INPUT_MEAN', DINOv2_INPUT_MEAN, persistent=False)
        self.register_buffer('DINOv2_INPUT_STD', DINOv2_INPUT_STD, persistent=False)
        self.max_size = 518
        self.hidden_size = self.model.config.hidden_size
        self.return_the_nth_hidden_states = return_the_nth_hidden_states

    def preprocess(self, image: torch.Tensor):
        (B, C, H, W) = image.shape
        assert C == 3 and H <= self.max_size and (W <= self.max_size)
        image = (image - self.DINOv2_INPUT_MEAN.to(image)) / self.DINOv2_INPUT_STD.to(image)
        return image

    def forward(self, image: torch.Tensor, **kwargs):
        dtype = image.dtype
        multi_image = False
        bsz = image.shape[0]
        if image.ndim == 5:
            multi_image = True
            image = rearrange(image, 'b n c h w -> (b n) c h w')
        image = self.preprocess(image)
        if self.return_the_nth_hidden_states >= 0:
            out = self.model(image.to(self.dtype), output_hidden_states=True)
            features = out.hidden_states[self.return_the_nth_hidden_states]
        else:
            features = self.model(image.to(self.dtype)).last_hidden_state
        if multi_image:
            features = rearrange(features, '(b n) t d -> b n t d', b=bsz)
        return features.to(dtype)

class DINOv3ImageEncoder(DINOv2ImageEncoder):

    def __init__(self, model_name: str, return_the_nth_hidden_states: int=-1):
        super().__init__(model_name, return_the_nth_hidden_states)
        self.max_size = 1024

    def forward(self, image: torch.Tensor, token_mask: Optional[torch.Tensor]=None):
        dtype = image.dtype
        multi_image = False
        bsz = image.shape[0]
        if image.ndim == 5:
            multi_image = True
            image = rearrange(image, 'b n c h w -> (b n) c h w')
        image = self.preprocess(image)
        if self.return_the_nth_hidden_states >= 0:
            out = self.model(image.to(self.dtype), output_hidden_states=True)
            features = out.hidden_states[self.return_the_nth_hidden_states]
        else:
            features = self.model(image.to(self.dtype)).last_hidden_state
        if token_mask is not None:
            token_mask = token_mask.view(-1, token_mask.shape[-2] * token_mask.shape[-1])
            register_features = features[:, :5]
            spatial_features = features[:, 5:]
            selected_features = spatial_features[token_mask].view(features.shape[0], -1, features.shape[-1])
            features = torch.cat([register_features, selected_features], dim=1)
        if multi_image:
            features = rearrange(features, '(b n) t d -> b n t d', b=bsz)
        return features.to(dtype)

class VGGTImageEncoder(nn.Module):

    def __init__(self, model_name: str='', return_the_nth_hidden_states: Tuple[int, ...]=(4, 11, 17, 23), return_point_depth: bool=False, *, state_dict=None):
        super().__init__()
        self.dtype = torch.bfloat16
        self.return_the_nth_hidden_states = return_the_nth_hidden_states
        self.return_point_depth = return_point_depth
        self.model = VGGT(enable_track=False)
        vggt_state_dict = load_file(str(model_name), device='cpu') if state_dict is None else state_dict
        self.model.load_state_dict(vggt_state_dict)
        if not return_point_depth:
            del self.model.point_head
            del self.model.depth_head
        self.model.track_head = None
        self.model.requires_grad_(False)
        self.model.eval()
        self.model = self.model.to(self.dtype)
        if return_point_depth:
            self.model.point_head = self.model.point_head.float()
            self.model.depth_head = self.model.depth_head.float()

    def forward(self, image: torch.Tensor, token_mask: Optional[torch.Tensor]=None) -> torch.Tensor:
        """
        Args:
            image: (B, N, C, H, W) multi-view images in [0, 1] range.

        Returns:
            (B, N, T, output_dim) fused multi-view features.
        """
        dtype = image.dtype
        image = image.to(self.dtype)
        (aggregated_tokens_list, patch_start_idx) = self.model.aggregator(image)
        cond = torch.stack([aggregated_tokens_list[i] for i in self.return_the_nth_hidden_states], dim=1)
        cond = cond.to(dtype)
        if not self.return_point_depth:
            return cond
        if self.model.point_head is None or self.model.depth_head is None:
            raise RuntimeError('VGGT dense point/depth condition requires point_head and depth_head.')
        self.model.point_head.float()
        self.model.depth_head.float()
        head_dtype = next(self.model.point_head.parameters()).dtype
        head_tokens = [tokens.to(head_dtype) for tokens in aggregated_tokens_list]
        head_images = image.to(head_dtype)
        autocast_device = 'cuda' if image.device.type == 'cuda' else 'cpu'
        with torch.amp.autocast(autocast_device, enabled=False):
            (points, _) = self.model.point_head(head_tokens, images=head_images, patch_start_idx=patch_start_idx)
            (depth, _) = self.model.depth_head(head_tokens, images=head_images, patch_start_idx=patch_start_idx)
        dense_cond = torch.cat([points, depth[..., :1]], dim=-1).to(dtype)
        return VGGTImageEncoderOutput(tokens=cond, pointmap_dense_cond=dense_cond)
