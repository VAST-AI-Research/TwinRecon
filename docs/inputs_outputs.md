# Input and output contract

## Inputs

Pass 2–6 ordered, pre-segmented square RGBA images to `TwinReconPipeline` as
PIL images or file paths. Images may have different square resolutions. Each
image must contain both fully transparent background and pixels with positive
alpha. Soft alpha edges are supported.

For the CLI, number each object's PNGs as `name_1.png`, `name_2.png`, and so on.
The numeric suffix gives the view order. Use `--validate-inputs` to check the
inputs before loading any model.

## Rectangular cutouts

For segmented rectangular images, call `prepare_rgba_image` before inference.
It crops to the alpha bounding box and centers the cutout on a transparent
square, preserving the original foreground pixels. It returns the prepared image
and a transform containing the `original_to_prepared` pixel matrix.

Intrinsics and PointMap pixel coordinates refer to the square images passed to
the pipeline. To map prepared pixels back to the rectangular image, apply the
inverse transform in `(x, y)` pixel order. For intrinsics use
`K_original = inverse(original_to_prepared) @ K_prepared`. The same extrinsics
apply in both image coordinate systems.

## Outputs

The Python call returns a `ReconstructionResult`. Use `result.save(output)` to
export into a new or empty directory. The CLI writes the same files.

| File | Contents |
|---|---|
| `mesh.glb` | Untextured surface mesh. |
| `pointmaps.npz` | `points` has shape `(V, H, W, 3)`. `mask` and `camera_mask` have shape `(V, H, W)`. `image_hw` gives `(row, column)` pixel coordinates in the input images and has shape `(V, H, W, 2)`. |
| `cameras.npz` | `extrinsics` has shape `(V, 3, 4)` and maps world to camera as `x_camera = R @ x_world + t`. `intrinsics` has shape `(V, 3, 3)` and follows OpenCV pixel conventions. |
| `metadata.json` and `status.json` | Run settings, export metadata and completion status. |

Both NPZ files include `view_order` and `image_sizes_hw`. `V` follows the input
view order, and `H`, `W` denote the PointMap grid dimensions. Mesh, PointMaps and
camera extrinsics share the same right-handed Y-up world frame.
