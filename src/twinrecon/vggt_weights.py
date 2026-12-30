"""Load the original VGGT base with the object-level LoRA."""

import json
import math
from threading import Lock

from safetensors.torch import load_file
import torch

from .encoders import VGGTImageEncoder
from .resources import VGGT_FULL, VGGT_LORA_FILES, VGGT_MODES


_MERGE_LOCK = Lock()
_ADAPTER_PREFIX = "base_model.model."


def _load_base(path):
    if path.suffix == ".safetensors":
        state = load_file(path)
    else:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        state = checkpoint.get("model", checkpoint)
    return {name: tensor for name, tensor in state.items() if not name.startswith("track_head.")}


@torch.no_grad()
def _merge(state, directory, device):
    config = json.loads((directory / "adapter_config.json").read_text())
    rank, alpha = config["r"], config["lora_alpha"]
    targets = config["target_modules"]
    if (config["peft_type"] != "LORA" or not isinstance(rank, int) or rank < 1
            or not math.isfinite(alpha) or not isinstance(targets, list) or not targets
            or config.get("bias", "none") != "none"
            or any(config.get(key) for key in ("fan_in_fan_out", "rank_pattern", "alpha_pattern",
                                             "use_rslora", "use_dora", "lora_bias", "modules_to_save"))):
        raise ValueError("Unsupported VGGT LoRA configuration")
    factors = load_file(directory / "adapter_model.safetensors")
    expected = {f"{_ADAPTER_PREFIX}{name}.lora_{side}.weight" for name in targets for side in ("A", "B")}
    if set(factors) != expected:
        raise ValueError("VGGT LoRA config and tensors disagree")

    with _MERGE_LOCK:
        precision = torch.get_float32_matmul_precision()
        if device.type == "cuda":
            # Match the arithmetic used for the reference VGGT-Object export on Ampere.
            torch.set_float32_matmul_precision("high")
        try:
            for name in targets:
                weight = state.get(name + ".weight")
                a = factors[f"{_ADAPTER_PREFIX}{name}.lora_A.weight"]
                b = factors[f"{_ADAPTER_PREFIX}{name}.lora_B.weight"]
                if (weight is None or weight.ndim < 2 or a.ndim != weight.ndim
                        or a.shape != (rank,) + weight.shape[1:]
                        or b.shape != (weight.shape[0], rank) + (1,) * (weight.ndim - 2)
                        or not (weight.dtype == a.dtype == b.dtype == torch.float32)):
                    raise ValueError(f"Incompatible VGGT LoRA target: {name}")
                with torch.autocast(device.type, enabled=False):
                    update = b.to(device).flatten(1) @ a.to(device).flatten(1)
                    state[name + ".weight"] = (weight.to(device) + update.reshape_as(weight).mul_(alpha / rank)).cpu()
        finally:
            torch.set_float32_matmul_precision(precision)


def load_vggt_encoder(weights, identity, device, dtype, *, mode, commercial_base=None):
    if mode not in VGGT_MODES:
        raise ValueError(f"Unknown VGGT loading mode: {mode}")
    files = identity["files"]
    split = set(VGGT_LORA_FILES).issubset(files)
    if not split and mode != "merged":
        raise ValueError("Unmerged VGGT requires LoRA model resources")
    if mode == "commercial-unmerged" and commercial_base is None:
        raise ValueError("Provide the Commercial VGGT base checkpoint")

    path = weights / VGGT_FULL
    state = None
    if split:
        original_base = weights / VGGT_LORA_FILES[0]
        state = _load_base(commercial_base if mode == "commercial-unmerged" else original_base)
        if mode == "merged":
            _merge(state, path.parent, device)
    encoder = VGGTImageEncoder(str(path), (4, 11, 17, 23), return_point_depth=True,
                               state_dict=state).to(device=device, dtype=dtype)
    encoder.model.point_head.float()
    encoder.model.depth_head.float()
    if mode != "merged":
        try:
            from peft import PeftModel
        except ImportError as exc:
            raise ImportError("Install the vggt-unmerged extra to load LoRA without merging") from exc
        encoder.model = PeftModel.from_pretrained(encoder.model, path.parent, is_trainable=False)
    return encoder
