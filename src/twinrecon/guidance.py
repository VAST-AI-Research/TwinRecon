from __future__ import annotations

from typing import *

import math, torch

def needs_unconditional_forward(geometry_guidance_scale: float, pointmap_guidance_scale: float) -> bool:
    """Return whether either branch needs an unconditional prediction."""
    return not (math.isclose(float(geometry_guidance_scale), 1.0) and math.isclose(float(pointmap_guidance_scale), 1.0))

def apply_cfg(conditional: torch.Tensor, unconditional: torch.Tensor | None, guidance_scale: float, *, branch_name: str) -> torch.Tensor:
    """Apply CFG to one branch while keeping scale=1 exactly conditional."""
    scale = float(guidance_scale)
    if not math.isfinite(scale) or scale < 0.0:
        raise ValueError(f'{branch_name} guidance scale must be finite and non-negative, got {scale}.')
    if math.isclose(scale, 1.0):
        return conditional
    if unconditional is None:
        raise ValueError(f'{branch_name} guidance scale {scale} requires an unconditional prediction.')
    if conditional.shape != unconditional.shape:
        raise ValueError(f'{branch_name} conditional/unconditional shape mismatch: {tuple(conditional.shape)} vs {tuple(unconditional.shape)}.')
    return unconditional + scale * (conditional - unconditional)

def combine_branch_predictions(*, geometry_conditional: torch.Tensor, geometry_unconditional: torch.Tensor | None, pointmap_conditional: torch.Tensor, pointmap_unconditional: torch.Tensor | None, geometry_guidance_scale: float, pointmap_guidance_scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Combine the raw conditional/unconditional outputs branch by branch."""
    geometry = apply_cfg(geometry_conditional, geometry_unconditional, geometry_guidance_scale, branch_name='geometry')
    pointmap = apply_cfg(pointmap_conditional, pointmap_unconditional, pointmap_guidance_scale, branch_name='pointmap')
    return (geometry, pointmap)
