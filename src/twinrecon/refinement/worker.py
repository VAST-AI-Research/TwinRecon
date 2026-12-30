"""Isolated external Pixal3D worker; never changes upstream source files."""
import contextlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from twinrecon.refinement.geometry import prepare
from twinrecon.refinement.vertex_rgb import to_glb
from twinrecon.io import digest, write_json


@contextlib.contextmanager
def hooks(native, pipeline, coords, frame, receipt):
    import o_voxel
    import pixal3d.trainers.flow_matching.mixins.image_conditioned_proj as projection
    old_calc = projection.compute_relative_calc_mat
    old_structure = pipeline.sample_sparse_structure
    old_export, old_init = o_voxel.postprocess.to_glb, native.init_pipeline
    old_check = native.check_main_view

    def calc(cameras, distance, front):
        receipt["projection_calls"] += 1
        return cameras.float() if frame == "canonical" else old_calc(cameras, distance, front)

    def structure(cond, resolution, num_samples=1, sampler_params=None):
        if resolution != 32 or num_samples != 1:
            raise ValueError("Only one surface32-conditioned object is supported")
        receipt["structure_calls"] += 1
        return coords.to(pipeline.device)

    def export(**kwargs):
        receipt["decoded_vertices"] = len(kwargs["vertices"])
        receipt["decoded_faces"] = len(kwargs["faces"])
        return to_glb(**kwargs)

    projection.compute_relative_calc_mat = calc
    pipeline.sample_sparse_structure = structure
    o_voxel.postprocess.to_glb = export
    native.init_pipeline = lambda *args, **kwargs: pipeline
    native.check_main_view = lambda views: print(f"[Camera] Adapter conditioning frame: {frame}", flush=True)
    try:
        yield
    finally:
        projection.compute_relative_calc_mat = old_calc
        pipeline.sample_sparse_structure = old_structure
        o_voxel.postprocess.to_glb = old_export
        native.init_pipeline = old_init
        native.check_main_view = old_check


def main():
    import numpy as np
    import torch
    import trimesh
    request = json.loads(Path(sys.argv[1]).read_text())
    output = Path(request["output"])
    work = output / "_work"
    started = time.monotonic()
    fraction = float(os.environ.get("PIXAL3D_GPU_MEMORY_FRACTION", "0.55"))
    torch.cuda.set_per_process_memory_fraction(fraction)
    torch.cuda.reset_peak_memory_stats()
    try:
        record = prepare(request["prediction"], request["images"], work, request["frame"])
        sys.path.insert(0, request["repo"])
        import inference_mv as native
        from o_voxel.convert import mesh_to_flexible_dual_grid
        with np.load(work / "structure.npz") as data:
            vertices, faces = data["vertices"], data["faces"]
        coords, _, _ = mesh_to_flexible_dual_grid(torch.from_numpy(vertices).float(),
            torch.from_numpy(faces.copy()).int(), grid_size=32,
            aabb=[[-.5, -.5, -.5], [.5, .5, .5]])
        coords = torch.unique(coords.cpu().int(), dim=0)
        if not len(coords) or coords.min() < 0 or coords.max() >= 32:
            raise ValueError("Invalid surface32 structure")
        coords = torch.cat([torch.zeros_like(coords[:, :1]), coords], dim=1)
        np.save(work / "surface32.npy", coords.numpy())
        record.update(structure_voxels=len(coords), projection_calls=0, structure_calls=0)
        pipeline = native.init_pipeline(request["model"], "pipeline_mv.json", low_vram=True)
        with hooks(native, pipeline, coords, request["frame"], record):
            native.run_inference(str(work / "views"), str(work / "native.glb"),
                num_views=len(request["images"]), seed=request["seed"],
                model_path=request["model"], config_file="pipeline_mv.json",
                low_vram=True, resolution=1024)
        if record["structure_calls"] != 1 or not record["projection_calls"]:
            raise RuntimeError("Pixal3D did not consume the provided structure/cameras")
        model = trimesh.load(work / "native.glb", force="mesh", process=False)
        model.apply_transform(np.asarray(record["native_to_source"]))
        model.export(output / "mesh.glb", include_normals=True)
        if len(model.vertices) != record["decoded_vertices"] or len(model.faces) != record["decoded_faces"]:
            raise RuntimeError("Export changed the original decoded geometry")
        for name in ("cameras.npz", "pointmaps.npz"):
            shutil.copyfile(Path(request["prediction"]) / name, output / name)
        record.update(method="TwinRecon + Pixal3D", pixal_revision="f7cf38429b0bd264f1995f0f8743a88b1c728b94",
            seed=request["seed"], resolution=1024, export="original topology; vertex base RGB; no UV bake",
            pointmap_source="unchanged TwinRecon", camera_source="unchanged TwinRecon",
            elapsed_seconds=time.monotonic() - started,
            peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved())
        write_json(output / "refinement.json", record)
        write_json(output / "status.json", dict(success=True, files={
            name: digest(output / name) for name in ("mesh.glb", "cameras.npz", "pointmaps.npz", "refinement.json")}))
    except Exception as error:
        write_json(output / "status.json", dict(success=False, error_type=type(error).__name__, error=str(error)))
        raise


if __name__ == "__main__":
    main()
