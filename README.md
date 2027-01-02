<div align="center">

<h1>TwinRecon: Unposed Generative Reconstruction<br>via Coupled Shape-Pointmap Diffusion</h1>

<h3>SIGGRAPH Asia 2026</h3>

<p>
<a href="http://jinjianzhao.github.io/">Jinjian Zhao</a><sup>1,2,*</sup> &emsp;
<a href="https://scholar.google.com/citations?user=HA5zLp4AAAAJ&amp;hl=zh-CN">Jiahao Chang</a><sup>1,*</sup> &emsp;
<a href="https://scholar.google.com/citations?user=x5gpN0sAAAAJ&amp;hl=zh-CN">Yushuang Wu</a><sup>2,†</sup> &emsp;
<a href="https://xianzuwu.github.io/">Xianzu Wu</a><sup>1,3</sup><br>
<a href="https://yanpei.me/">Yan-Pei Cao</a><sup>2</sup> &emsp;
<a href="https://scholar.google.com/citations?user=5TEI1eAAAAAJ&amp;hl=zh-CN">Zi-Xin Zou</a><sup>2,‡</sup> &emsp;
<a href="https://sse.cuhk.edu.cn/en/faculty/hanxiaoguang">Xiaoguang Han</a><sup>1,3,‡</sup>
</p>

<p>
<sup>1</sup> SSE, The Chinese University of Hong Kong, Shenzhen<br>
<sup>2</sup> VAST &emsp; <sup>3</sup> Shenzhen Loop Area Institute
</p>

<p><sup>*</sup> Equal contribution &emsp; <sup>†</sup> Project leader &emsp; <sup>‡</sup> Corresponding authors</p>

[![Project Page](https://img.shields.io/badge/Project_Page-TwinRecon-3276A8)](https://jinjianzhao.github.io/TwinRecon/)
[![Paper](https://img.shields.io/badge/Paper-PDF-B64040)](https://jinjianzhao.github.io/TwinRecon/assets/papers/TwinRecon.pdf)
[![arXiv](https://img.shields.io/badge/arXiv-2612.50274-b31b1b)](https://arxiv.org/abs/2612.50274)
[![alphaXiv Discussion](https://img.shields.io/badge/alphaXiv-Discussion-59636e)](https://www.alphaxiv.org/abs/2612.50274)
[![Hugging Face Paper](https://img.shields.io/badge/Hugging_Face-Paper-237441?logo=huggingface)](https://huggingface.co/papers/2612.50274)
[![Models](https://img.shields.io/badge/Models-Hugging_Face-C79C37)](https://huggingface.co/Jian0000/TwinRecon)
[![Code](https://img.shields.io/badge/Code-GitHub-24292E?logo=github)](https://github.com/VAST-AI-Research/TwinRecon)

</div>

<p align="center">
  <img src="assets/teaser.png" width="1100" alt="TwinRecon teaser: sparse input images, reconstructed shapes and cameras, and canonical pointmaps.">
</p>

<p align="center"><em>From sparse, unposed images to 3D geometry, canonical pointmaps, and recovered camera poses.</em></p>

## Overview

TwinRecon reconstructs 3D objects from sparse, unposed multi-view images. It jointly generates canonical geometry and per-view canonical pointmaps through coupled diffusion, connecting global shape completion with dense pixel-to-geometry correspondences. The generated pointmaps support camera pose recovery through PnP, giving shapes and cameras in a shared coordinate frame.

## Method Overview

<p align="center">
  <img src="assets/overview.png" width="1100" alt="Implementation overview: multi-view conditions, coupled geometry and pointmap denoising with shared self-attention, geometry decoding, and PnP camera recovery.">
</p>

Geometry and pointmaps exchange information through shared self-attention during denoising. Geometry provides a global shape prior, while canonical pointmaps connect the generated object to its observed pixels. The released implementation uses DINOv3 and VGGT for image conditioning and recovers camera poses from the generated pointmaps.

## Qualitative Results

<p align="center">
  <a href="assets/results.jpg"><img src="assets/results.jpg" width="1100" alt="Five examples, each showing four input images on the left and four reconstructed Mesh views on the right."></a>
</p>

**Left: provided input images. Right: predicted Mesh rendered from the recovered cameras.** Blue is a visualization material. Each row preserves the same four-view order.

Example inputs are in [examples](examples/), with numeric suffixes indicating view order.

## VGGT Versions

VGGT-Object provides a LoRA adapter trained on `VGGT-1B` that can also be used with `VGGT-1B-Commercial`.

- `--vggt-mode merged` (default) merges the LoRA into VGGT-1B at load time.
- `--vggt-mode unmerged` loads VGGT-1B and keeps the LoRA separate during inference.
- `--vggt-mode commercial-unmerged` loads VGGT-1B-Commercial and keeps the LoRA separate during inference.

The Python API accepts the same choices through `vggt_mode`. Install `.[vggt-unmerged]` to use either unmerged mode.

### Dora (4 views)

| VGGT weights | Geometry CFG | CD ↓ | Absolute RRE (°) ↓ | Relative RRE (°) ↓ |
|---|---:|---:|---:|---:|
| VGGT-1B + LoRA (merged) | 5 | 0.0278 | 1.63 | 1.27 |
| VGGT-1B + LoRA (merged) | 9 | 0.0275 | 1.37 | 1.24 |
| VGGT-1B + LoRA | 9 | 0.0277 | 1.37 | 1.24 |
| VGGT-1B-Commercial + LoRA | 9 | 0.0280 | 1.54 | 1.34 |

### OmniObject3D (4 views)

| VGGT weights | Geometry CFG | CD ↓ | Absolute RRE (°) ↓ | Relative RRE (°) ↓ |
|---|---:|---:|---:|---:|
| VGGT-1B + LoRA (merged) | 5 | 0.0342 | 1.67 | 1.96 |
| VGGT-1B + LoRA (merged) | 9 | 0.0336 | 1.61 | 1.94 |
| VGGT-1B + LoRA | 9 | 0.0339 | 1.55 | 1.86 |
| VGGT-1B-Commercial + LoRA | 9 | 0.0341 | 1.55 | 1.87 |

## Installation

The validated environment uses Python 3.12, PyTorch 2.7, CUDA, and a BF16-capable NVIDIA GPU. See the [installation guide](docs/installation.md) for the tested environment.

```bash
git clone https://github.com/VAST-AI-Research/TwinRecon.git
cd TwinRecon
python -m pip install -c requirements-tested.txt -e .
```

## Model Resources

| Resource | Source |
|---|---|
| Joint model and shape decoder | [TwinRecon](https://huggingface.co/Jian0000/TwinRecon) |
| VGGT-Object LoRA | [VGGT-Object](https://huggingface.co/Jian0000/VGGT-Object) |
| Unmodified DINOv3 H+/16 | [Hugging Face](https://huggingface.co/facebook/dinov3-vith16plus-pretrain-lvd1689m) |

## Quick Start

Validate the included four-view example, then reconstruct it:

```bash
python infer.py --input examples --case figurine --validate-inputs

python infer.py --input examples --case figurine \
  --weights Jian0000/TwinRecon --output outputs/demo
```

The result is saved under `outputs/demo/figurine/`:

| Output | Content |
|---|---|
| `mesh.glb` | Reconstructed 3D surface |
| `pointmaps.npz` | Per-view canonical PointMaps and masks |
| `cameras.npz` | Recovered camera extrinsics and intrinsics |

**Inputs** are 2–6 ordered, pre-segmented square RGBA images with transparent backgrounds.

<details>
<summary><strong>Python API and rectangular input preparation</strong></summary>

```python
from twinrecon import TwinReconPipeline

pipeline = TwinReconPipeline.from_pretrained("Jian0000/TwinRecon")
images = [f"examples/figurine_{i}.png" for i in range(1, 5)]
result = pipeline(images)
result.save("outputs/example")
```

For an already-segmented rectangular image:

```python
from twinrecon import prepare_rgba_image

square, transform = prepare_rgba_image("segmented_view.png")
```

Prepare each rectangular view before passing the ordered images to the pipeline. The returned transform records the crop/pad mapping. Output camera intrinsics and PointMap image coordinates refer to the prepared square canvas.

</details>

See the [input and output reference](docs/inputs_outputs.md) for file formats and camera coordinates.

## Optional Pixal3D Refinement

An optional second stage uses the full Twin Mesh, its predicted cameras, and the
same **2–6 ordered inputs** to refine geometry and predict vertex base RGB.
**Canonical** is the default conditioning frame; **First-view aligned** anchors
conditioning to the first input camera. Both exports return to the original Twin
coordinate frame and units. PointMaps and cameras remain Twin predictions.

Pixal3D is an **external dependency**: clone the
[official repository](https://github.com/TencentARC/Pixal3D), check out
`f7cf38429b0bd264f1995f0f8743a88b1c728b94`, and create its environment following
the upstream instructions. Set `PIXAL3D_ROOT` to that checkout and
`PIXAL3D_PYTHON` to its environment's Python executable. Optionally set
`PIXAL3D_MODEL` to a cached official model directory; otherwise the official
`TencentARC/Pixal3D` model repository is used.

```bash
twinrecon --input examples --case figurine --output outputs/demo \
  --refine pixal3d --pixal-frame canonical
```

The original Twin outputs stay in the case directory. The second-stage outputs
are saved separately under `pixal3d/`. To refine an existing saved prediction:

```python
from twinrecon import refine_with_pixal3d

refine_with_pixal3d(
    prediction="outputs/demo/figurine",
    images=ordered_input_paths,  # exact square RGBA files used for Twin inference
    output="outputs/refined_character",
    frame="canonical",         # or "first_view"
)
```

Refined outputs preserve the full mesh and store color as vertex RGB.

## Citation

```bibtex
@inproceedings{zhao2026twinrecon,
  title     = {{TwinRecon}: Unposed Generative Reconstruction
               via Coupled Shape-Pointmap Diffusion},
  author    = {Zhao, Jinjian and Chang, Jiahao and Wu, Yushuang
               and Wu, Xianzu and Cao, Yan-Pei and Zou, Zi-Xin
               and Han, Xiaoguang},
  booktitle = {SIGGRAPH Asia 2026 Conference Papers},
  series    = {SA Conference Papers '26},
  year      = {2026},
  publisher = {Association for Computing Machinery},
  numpages  = {11},
  doi       = {10.1145/3829340.3842183}
}
```

## Acknowledgements

This work is partially supported by the Shenzhen Loop Area Institute under grant FPF10120260001 and Guangdong Provincial Fund for Distinguished Young Scholars No. 2023B1515020055.
