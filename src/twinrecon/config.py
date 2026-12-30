"""Inference settings; contains no training configuration."""
from dataclasses import dataclass
from importlib.resources import files
import json
import math
from pathlib import Path


def load_model_config(path=None):
    """Read bundled model metadata, with an explicit path for legacy callers."""
    resource = Path(path) if path is not None else files('twinrecon').joinpath('configs/model.json')
    return json.loads(resource.read_text(encoding='utf-8'))


@dataclass(frozen=True)
class InferenceConfig:
    geometry_cfg: float = 9.0
    pointmap_cfg: float = 1.0
    sample_steps: int = 25
    sampling_shift: float = 3.0
    seed: int = 0
    noise_std: float = 1.0
    num_train_timesteps: int = 1000  # Scheduler's time-coordinate scale.
    mask_image_tokens: bool = False
    pointmap_condition_mode: str = "dense_xyz_depth"

    def __post_init__(self):
        if not math.isfinite(self.geometry_cfg) or self.geometry_cfg < 0:
            raise ValueError("Geometry CFG must be finite and nonnegative")
        if self.pointmap_cfg != 1.0:
            raise ValueError("This release fixes PointMap CFG to 1")
        if self.sample_steps < 1 or self.sampling_shift not in (1.0, 3.0):
            raise ValueError("Steps must be positive; shift must be 1 or 3")
