"""Load portable model-only resources; no training identity is required."""
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from .models.twinrecon import TwinReconCModel
from .resources import VGGT_FULL, VGGT_LORA_FILES


def load_denoiser(weights: Path, model_config: dict, device, dtype):
    model = TwinReconCModel(**model_config).eval().requires_grad_(False)
    model.geometry.pe = None
    model.geometry.pos_embed = None
    model.to(device=device, dtype=dtype)
    model.init_weights(buffer_device=None)
    if model.geometry.pos_embed.dtype != torch.complex128:
        raise RuntimeError("Geometry RoPE must retain its complex128 dtype")
    state = load_file(str(weights / "twin/model.safetensors"))
    model.load_state_dict(state, strict=True)
    return model


def load_identity(weights: Path):
    identity = json.loads((weights / "manifest.json").read_text())
    if identity.get("format_version") != 1 or not isinstance(identity.get("files"), dict):
        raise ValueError("Unsupported model-resource manifest")
    required = {"twin/model.safetensors",
                "dinov3/model.safetensors", "dinov3/config.json",
                "shape_decoder/model.safetensors", "shape_decoder/config.json"}
    if not required.issubset(identity["files"]):
        raise ValueError("Incomplete model-resource manifest")
    if VGGT_FULL not in identity["files"] and not set(VGGT_LORA_FILES).issubset(identity["files"]):
        raise ValueError("Model manifest requires a complete VGGT checkpoint or a base and LoRA")
    base = weights.resolve()
    for name, record in identity["files"].items():
        if Path(name).is_absolute():
            raise ValueError("Resource names must be relative")
        path = (base / name).resolve()
        if not path.is_relative_to(base) or not path.is_file() or path.stat().st_size != record["size"]:
            raise ValueError(f"Missing or invalid model resource: {name}")
    return identity
