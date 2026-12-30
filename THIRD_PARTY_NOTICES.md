# Third-party notices

TwinRecon's original inference integration is MIT licensed. Third-party code,
model weights and example images retain their respective terms.

- `_vendor/vggt/` contains Meta VGGT inference components with their original
  notices. The intrinsics calculation in `camera.py` is adapted from VGGT's
  `vggt/utils/pose_enc.py`. See the bundled VGGT `LICENSE.txt`.
- `models/layers.py`, `models/blocks.py`, and `models/twinrecon.py` include
  adaptations from [the Diffusers Wan Transformer](https://github.com/huggingface/diffusers/blob/v0.33.1/src/diffusers/models/transformers/transformer_wan.py).
  Rotary frequency generation in `models/layers.py` uses [Diffusers'
  `embeddings.py`](https://github.com/huggingface/diffusers/blob/v0.33.1/src/diffusers/models/embeddings.py).
  The Diffusers adaptations carry source copyright and modification notices.
  Their Apache-2.0 license text is in `licenses/Apache-2.0.txt`.
- `_vendor/shape_decoder/` contains the decoder-only ShapeDiff/Tripo2 components.
  Its ordinary attention processors are adapted from
  [TripoSG](https://github.com/VAST-AI-Research/TripoSG); see the upstream MIT
  notice in `licenses/TripoSG-MIT.txt`. Its DiT block retains the HunyuanDiT
  and Hugging Face Apache-2.0 header. See `licenses/Apache-2.0.txt`.
- DINOv3 and VGGT weights are obtained separately under their respective
  model terms.
- `examples/` contains selected segmented input images. These assets retain their source rights
  and are not relicensed as project-authored MIT code.
- Optional Pixal3D refinement imports a separately installed
  [TencentARC/Pixal3D](https://github.com/TencentARC/Pixal3D) checkout and loads its
  official model resources under the upstream license, notices, and model terms.
