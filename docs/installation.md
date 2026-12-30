# Installation

The tested setup uses Python 3.12, PyTorch 2.7 with CUDA, and a BF16-capable NVIDIA GPU. Install a compatible CUDA build of PyTorch, then run:

```bash
python -m pip install -c requirements-tested.txt -e .
```

## Load TwinRecon

```python
from twinrecon import TwinReconPipeline

pipeline = TwinReconPipeline.from_pretrained("Jian0000/TwinRecon")
```

## VGGT loading modes

- `--vggt-mode merged` (default) merges the LoRA into VGGT-1B at load time.
- `--vggt-mode unmerged` loads VGGT-1B and keeps the LoRA separate during inference.
- `--vggt-mode commercial-unmerged` loads VGGT-1B-Commercial and keeps the LoRA separate during inference.

The Python API uses the same values through `vggt_mode`. For either unmerged mode, install the optional dependency:

```bash
python -m pip install -c requirements-tested.txt -e '.[vggt-unmerged]'
```

## Local weights

To use an existing official DINOv3 directory, pass `--dinov3-directory` on the command line or `dinov3_directory` in the Python API.

Load a complete local weight bundle with `--weights ./weights` or `TwinReconPipeline.from_pretrained("./weights")`. Use `--local-files-only` or `local_files_only=True` to load from the local cache offline.
