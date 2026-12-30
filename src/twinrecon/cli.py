"""Command-line adapter for the same public inference API."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

from .config import InferenceConfig
from .io import check_output_path, discover_cases, load_input_images, write_json
from .resources import DEFAULT_REPOSITORY, VGGT_FULL, VGGT_LORA_FILES, VGGT_MODES


def main(argv=None, *, root=None):
    defaults = Path.cwd() if root is None else Path(root)
    local_weights = defaults / 'weights'
    local_complete = all((local_weights / name).is_file() for name in (
        'manifest.json', 'twin/model.safetensors',
        'dinov3/model.safetensors', 'dinov3/config.json',
        'shape_decoder/model.safetensors', 'shape_decoder/config.json'))
    local_complete = local_complete and ((local_weights / VGGT_FULL).is_file()
        or all((local_weights / name).is_file() for name in VGGT_LORA_FILES))
    parser = argparse.ArgumentParser(description='TwinRecon reconstruction from pre-segmented, square RGBA images')
    parser.add_argument('--input', type=Path,
                        help='Directory of square RGBA images; named groups use name_1.png, name_2.png, …')
    parser.add_argument('--case', help='Select one named image group, for example figurine')
    parser.add_argument('--output', type=Path, default=defaults / 'outputs/demo')
    parser.add_argument('--weights', default=str(local_weights) if local_complete else DEFAULT_REPOSITORY,
                        help='Local resources or a Hugging Face model repo (default: TwinRecon)')
    parser.add_argument('--cache-dir', type=Path, help='Optional Hugging Face model cache')
    parser.add_argument('--dinov3-directory', type=Path, help='Optional complete official DINOv3 directory')
    parser.add_argument('--vggt-mode', choices=VGGT_MODES, default='merged',
                        help='VGGT LoRA loading mode (default: merged)')
    parser.add_argument('--vggt-commercial-base', type=Path, help='Optional official Commercial checkpoint file')
    parser.add_argument('--local-files-only', action='store_true', help='Use cached resources without network access')
    parser.add_argument('--config', type=Path, help='Optional inference settings JSON')
    parser.add_argument('--cfg', type=float, help='Geometry CFG override (default 9)')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--save-latent', action='store_true')
    parser.add_argument('--validate-inputs', action='store_true', help='Check input format and masks without loading models')
    parser.add_argument('--compile-image-encoder', action='store_true', help='Compile DINO for the reference execution path')
    parser.add_argument('--refine', choices=['pixal3d'], help='Optional external second stage')
    parser.add_argument('--pixal-frame', choices=['canonical', 'first_view'], default='canonical')
    parser.add_argument('--pixal-root', type=Path, help='External official Pixal3D checkout (or PIXAL3D_ROOT)')
    parser.add_argument('--pixal-python', help='Python from the external Pixal3D environment (or PIXAL3D_PYTHON)')
    parser.add_argument('--pixal-model', help='Official model repo or cached directory (or PIXAL3D_MODEL)')
    args = parser.parse_args(argv)
    cases = discover_cases(args.input if args.input is not None else defaults / 'examples')
    selected = args.case if args.case is not None else ('figurine' if args.input is None else None)
    if selected is not None:
        cases = [(case, paths) for case, paths in cases if case.name == selected]
        if not cases:
            raise ValueError(f"No image group named {selected!r}")
    settings = json.loads(args.config.read_text()) if args.config else {}
    config = InferenceConfig(**settings)
    overrides = {}
    if args.cfg is not None:
        overrides['geometry_cfg'] = args.cfg
    if args.seed is not None:
        overrides['seed'] = args.seed
    if overrides:
        config = replace(config, **overrides)
    for _, paths in cases:
        load_input_images(paths)
    if args.validate_inputs:
        print(json.dumps({case.name: [str(p.relative_to(
                              case if p.is_relative_to(case) else case.parent)) for p in paths]
                          for case, paths in cases}, indent=2))
        return
    for case, _ in cases:
        check_output_path(args.output / case.name)
    from .pipeline import TwinReconPipeline
    pipeline = TwinReconPipeline.from_pretrained(args.weights,
        cache_dir=args.cache_dir, dinov3_directory=args.dinov3_directory,
        local_files_only=args.local_files_only,
        compile_image_encoder=args.compile_image_encoder, vggt_mode=args.vggt_mode,
        vggt_commercial_base=args.vggt_commercial_base)
    for case, paths in cases:
        try:
            pipeline.infer_case(case, paths, args.output / case.name, config, args.save_latent)
        except Exception as error:
            write_json(args.output / case.name / 'status.json', dict(
                success=False, error_type=type(error).__name__, error=str(error)))
            raise
    if args.refine:
        # Do not keep both sets of models resident on the GPU.
        del pipeline
        import gc
        import torch
        gc.collect()
        torch.cuda.empty_cache()
        from .refinement import refine_with_pixal3d
        for case, paths in cases:
            refine_with_pixal3d(args.output / case.name, paths,
                args.output / case.name / 'pixal3d', frame=args.pixal_frame,
                repo=args.pixal_root, python=args.pixal_python, model=args.pixal_model)
