"""Optional refinement using a separately installed official Pixal3D checkout."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

from ..io import check_output_path, load_input_images

PIXAL_REVISION = "f7cf38429b0bd264f1995f0f8743a88b1c728b94"


def refine_with_pixal3d(prediction, images, output, *, frame="canonical",
                       repo=None, python=None, model=None, seed=42, timeout=1800):
    """Refine a saved Twin Mesh with its ordered inputs and predicted cameras.

    Pixal3D runs in a separate process/environment. Its code and weights are
    external dependencies. The returned directory contains the refined Mesh,
    unchanged Twin PointMaps/cameras, and provenance. All use the Twin frame.
    ``images`` must be the exact square RGBA inputs used for ``prediction``.
    """
    if frame not in ("canonical", "first_view"):
        raise ValueError("frame must be canonical or first_view")
    repo = repo or os.environ.get("PIXAL3D_ROOT")
    if not repo or not (Path(repo) / "inference_mv.py").is_file():
        raise ValueError("Set PIXAL3D_ROOT to an external official Pixal3D checkout")
    repo = Path(repo).resolve()
    git = ["git", "-c", f"safe.directory={repo}", "-C", str(repo)]
    revision = subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip()
    if revision != PIXAL_REVISION:
        raise ValueError(f"Use the tested Pixal3D revision {PIXAL_REVISION}")
    if subprocess.run(git + ["diff", "--quiet", "HEAD", "--", "inference_mv.py", "pixal3d"]).returncode:
        raise ValueError("The external Pixal3D model/inference source differs from the tested revision")
    prediction = Path(prediction).resolve()
    images = [Path(image).resolve() for image in images]
    load_input_images(images)
    for name in ("mesh.glb", "cameras.npz", "pointmaps.npz"):
        if not (prediction / name).is_file():
            raise ValueError(f"Missing Twin prediction: {name}")
    output = check_output_path(output).resolve()
    work = output / "_work"
    work.mkdir(parents=True)
    request = dict(prediction=str(prediction), images=list(map(str, images)),
                   output=str(output), repo=str(repo), frame=frame, seed=int(seed),
                   model=str(model or os.environ.get("PIXAL3D_MODEL", "TencentARC/Pixal3D")))
    request_file = work / "request.json"
    request_file.write_text(json.dumps(request, indent=2), encoding="utf-8")
    interpreter = str(python or os.environ.get("PIXAL3D_PYTHON") or sys.executable)
    command = [interpreter, str(Path(__file__).with_name("worker.py")), str(request_file)]
    environment = os.environ.copy()
    environment.setdefault("FLEX_GEMM_AUTOSAVE_AUTOTUNE_CACHE", "0")
    environment.setdefault("SPARSE_CONV_BACKEND", "flex_gemm")
    environment.setdefault("SPARSE_ATTN_BACKEND", "flash_attn")
    environment.setdefault("ATTN_BACKEND", "flash_attn")
    for variable, directory in (("TMPDIR", "tmp"), ("TRITON_CACHE_DIR", "triton"),
                                ("TORCH_EXTENSIONS_DIR", "extensions")):
        if not environment.get(variable):
            target = work / directory
            target.mkdir()
            environment[variable] = str(target)
    with (work / "worker.log").open("w") as log:
        subprocess.run(command, env=environment, stdout=log,
                       stderr=subprocess.STDOUT, check=True, timeout=timeout)
    status = json.loads((output / "status.json").read_text())
    if not status.get("success"):
        raise RuntimeError("Pixal3D refinement did not complete")
    return output


__all__ = ["refine_with_pixal3d"]
