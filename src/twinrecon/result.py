"""CPU reconstruction results with explicit, non-overwriting export."""
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .io import check_output_path, digest, write_json


@dataclass
class ReconstructionResult:
    """Mesh, PointMap and camera arrays in one right-handed Y-up world frame.

    ``pointmaps`` and ``cameras`` use the same keys as their exported NPZ files.
    The optional normalized latent stays on CPU. Prediction itself writes no files.
    """

    mesh: Any
    pointmaps: dict
    cameras: dict
    metadata: dict
    trace: Any
    latent: Any = None

    def save(self, output, *, save_latent=False):
        """Export a result to a new or empty directory; return its Path."""
        output = check_output_path(output)
        if save_latent and self.latent is None:
            raise ValueError('This result has no latent to save')
        output.mkdir(parents=True, exist_ok=True)
        try:
            self.mesh.export(output / 'mesh.glb')
            np.savez_compressed(output / 'pointmaps.npz', **self.pointmaps)
            np.savez_compressed(output / 'cameras.npz', **self.cameras)
            if save_latent:
                from safetensors.torch import save_file
                save_file({'latent': self.latent.cpu().contiguous()}, str(output / 'latent.safetensors'))
            write_json(output / 'metadata.json', self.metadata)
            write_json(output / 'trace.json', self.trace)
            write_json(output / 'status.json', dict(success=True, files={
                name: digest(output / name)
                for name in ['mesh.glb', 'pointmaps.npz', 'cameras.npz', 'metadata.json']
            }))
        except Exception as error:
            write_json(output / 'status.json', dict(success=False, error_type=type(error).__name__, error=str(error)))
            raise
        return output
