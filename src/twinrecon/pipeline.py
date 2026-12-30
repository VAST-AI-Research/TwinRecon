"""RGBA -> joint geometry/PointMap generation -> Mesh and GT-free TwinCam."""
from dataclasses import asdict, replace
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from . import camera
from .checkpoint import load_denoiser, load_identity
from .config import InferenceConfig, load_model_config
from .encoders import DINOv3ImageEncoder
from .io import check_output_path, digest, load_input_images
from .mesh import ZUP_TO_YUP, decode_mesh, load_decoder
from .preprocessing import preprocess_images
from .sampling import encode_conditions, run_denoise
from .result import ReconstructionResult
from .resources import DEFAULT_ENDPOINT, DEFAULT_REPOSITORY, VGGT_LORA_FILES, resolve_weights
from .vggt_weights import load_vggt_encoder


class TwinReconPipeline:
    def __init__(self, weights, config_path=None, device="cuda", *, compile_image_encoder=False,
                 vggt_mode="merged", vggt_commercial_base=None):
        if str(device).startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for this inference release")
        self.device = torch.device(device)
        self.dtype = torch.bfloat16
        self.weights = resolve_weights(weights)
        self.identity = load_identity(self.weights)
        self.model_config = load_model_config(config_path)
        self.model = load_denoiser(self.weights, self.model_config["architecture"], self.device, self.dtype)
        self.dino = DINOv3ImageEncoder(str(self.weights / "dinov3"), -1).to(device=self.device, dtype=self.dtype)
        self.vggt = load_vggt_encoder(
            self.weights, self.identity, self.device, self.dtype, mode=vggt_mode,
            commercial_base=Path(vggt_commercial_base).expanduser() if vggt_commercial_base else None,
        )
        self.vggt_mode = vggt_mode
        self.image_encoder_compiled = bool(compile_image_encoder)
        if self.image_encoder_compiled:
            self.dino.model = torch.compile(self.dino.model)
        self.decoder = None
        for model in (self.model, self.dino, self.vggt):
            model.eval().requires_grad_(False)

    @classmethod
    def from_pretrained(cls, weights=DEFAULT_REPOSITORY, *, device="cuda", token=None,
                        revision=None, local_files_only=False, cache_dir=None,
                        endpoint=DEFAULT_ENDPOINT, dinov3_directory=None,
                        compile_image_encoder=False, vggt_mode="merged", vggt_commercial_base=None):
        """Load local resources or pinned weights from the independent model repos."""
        resources = resolve_weights(weights, token=token, revision=revision,
            local_files_only=local_files_only, cache_dir=cache_dir, endpoint=endpoint,
            dinov3_directory=dinov3_directory)
        if (vggt_mode == "commercial-unmerged" and vggt_commercial_base is None
                and all((resources / name).is_file() for name in VGGT_LORA_FILES)):
            from huggingface_hub import hf_hub_download
            vggt_commercial_base = hf_hub_download(
                "facebook/VGGT-1B-Commercial", "model.safetensors",
                revision="ebb29a532abe92960eeb6903a5530f16990ef4ab",
                token=token, local_files_only=local_files_only, cache_dir=cache_dir, endpoint=endpoint,
            )
        return cls(resources, device=device, compile_image_encoder=compile_image_encoder,
                   vggt_mode=vggt_mode, vggt_commercial_base=vggt_commercial_base)

    @torch.inference_mode()
    def __call__(self, images, *, cfg=None, seed=None, config=None):
        """Reconstruct ordered, pre-segmented square RGBA images or paths."""
        config = config if config is not None else InferenceConfig()
        overrides = {}
        if cfg is not None:
            overrides['geometry_cfg'] = cfg
        if seed is not None:
            overrides['seed'] = seed
        if overrides:
            config = replace(config, **overrides)
        started = time.monotonic()
        images, view_names, input_records = load_input_images(images)
        batch = preprocess_images(images, cond_size=592, dense_size=518,
            pointmap_source_size=518, pointmap_target_size=74, pointmap_mask_threshold=0.5,
            padding_ratio=0.1, background=128., expected_views=len(images))
        conditional = encode_conditions(batch, config, self.dino, self.vggt,
            device=self.device, dtype=self.dtype, unconditional=False)
        unconditional = None
        if config.geometry_cfg != 1:
            unconditional = encode_conditions(batch, config, self.dino, self.vggt,
                device=self.device, dtype=self.dtype, unconditional=True, geometry_only=True)
        result, trace = run_denoise(self.model, batch, conditional, unconditional, config,
            device=self.device, dtype=self.dtype, sample_steps=config.sample_steps, seed=config.seed,
            geometry_guidance_scale=config.geometry_cfg, pointmap_guidance_scale=config.pointmap_cfg)
        latent = result["pred_latents"]
        xyz = result["pred_pointmaps_norm"][0].float().cpu().numpy() * self.model_config["pointmap_normalize_scale"]
        xyz = xyz @ ZUP_TO_YUP.T
        masks = result["pointmap_masks"][0].cpu().numpy()
        del conditional, unconditional, result
        torch.cuda.empty_cache()

        # Preserve the verified masked-bilinear mapping to original image pixels.
        grids, valid = [], []
        for image, crop in zip(images, batch["crop_pad_infos"]):
            grid, mask = camera.rebuild_pointmap_image_hw(image, crop, source_size=518,
                target_size=74, mask_threshold=0.5)
            grids.append(grid)
            valid.append(mask)
        image_hw = np.stack(grids)
        camera_masks = masks & np.stack(valid)
        original_images, sizes = camera.preprocess_vggt_nocrop_images(images, target_size=518, background=128.)
        processed_K = camera._estimate_processed_intrinsics(self.vggt, original_images,
            device=self.device, dtype=self.dtype)
        extrinsics, intrinsics, diagnostics = [], [], []
        cv2.setRNGSeed(int(config.seed) % (2**31-1))
        for i, image in enumerate(images):
            width, height = image.size
            K = camera.map_resized_intrinsics_to_original(processed_K[i], processed_height=518,
                processed_width=518, original_height=height, original_width=width)
            E, info = camera._solve_one_camera(xyz[i], camera_masks[i], image_hw[i], K,
                image_height=height, image_width=width, max_points=50000,
                iterations=2000, reprojection_error=25.)
            extrinsics.append(E); intrinsics.append(K); diagnostics.append(info)
        extrinsics, intrinsics = np.stack(extrinsics), np.stack(intrinsics)
        camera.validate_camera_arrays(extrinsics, intrinsics, num_views=len(images))
        reprojection = camera.pointmap_camera_geometry_diagnostics(extrinsics, intrinsics, xyz,
            camera_masks, [(im.height, im.width) for im in images])

        if self.decoder is None:
            self.decoder = load_decoder(self.weights, self.device)
        mesh = decode_mesh(latent, self.decoder, self.model_config["normalization_mean"],
                           self.model_config["normalization_std"])
        pointmaps = dict(points=xyz.astype(np.float32),
            mask=masks, camera_mask=camera_masks, image_hw=image_hw.astype(np.float32),
            image_sizes_hw=np.array(sizes), view_order=np.array(view_names))
        cameras = dict(extrinsics=extrinsics, intrinsics=intrinsics,
            view_order=np.array(view_names), image_sizes_hw=np.array(sizes))
        metadata = dict(case_id='case', settings=asdict(config),
            image_encoder_compiled=self.image_encoder_compiled,
            vggt_mode=self.vggt_mode,
            input_images=input_records,
            weight_manifest_sha256=digest(self.weights / "manifest.json"),
            coordinate_system="right-handed Y-up; Mesh, PointMap and camera world coordinates agree",
            camera_convention="OpenCV world-to-camera; intrinsics in original image pixels",
            camera_method="VGGT full-canvas intrinsics + Twin PointMap PnP; no GT",
            decoder=dict(dtype="bfloat16",dense_octree_depth=7,hierarchical_octree_depth=9),
            crop_pad=batch["crop_pad_infos"], camera_diagnostics=diagnostics,
            reprojection_diagnostics=reprojection, elapsed_seconds=time.monotonic()-started,
            mesh_vertices=len(mesh.vertices), mesh_faces=len(mesh.faces),
            versions=dict(torch=torch.__version__,opencv=cv2.__version__))
        return ReconstructionResult(mesh, pointmaps, cameras, metadata, trace,
                                    latent.detach().cpu().contiguous())

    def infer_case(self, case_dir, paths, output, config=InferenceConfig(), save_latent=False):
        """Compatibility wrapper: reconstruct, save, and return the result."""
        output = check_output_path(output)
        case_dir = Path(case_dir)
        paths = [Path(path) for path in paths]
        input_root = (case_dir if all(path.is_relative_to(case_dir) for path in paths)
                      else case_dir.parent)
        input_records = [dict(file=str(path.relative_to(input_root)), sha256=digest(path))
                         for path in paths]
        result = self(paths, config=config)
        result.metadata['case_id'] = case_dir.name
        result.metadata['input_images'] = input_records
        result.save(output, save_latent=save_latent)
        print(f"DONE {case_dir.name}: {len(paths)} views, {len(result.mesh.faces)} faces, "
              f"{result.metadata['elapsed_seconds']:.1f}s", flush=True)
        return result
