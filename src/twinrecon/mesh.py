"""Decoder-only ShapeDiff VAE and the verified BF16 octree7/9 mesh path."""
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
import trimesh

from ._vendor.shape_decoder.decoder import Tripo2Decoder
from ._vendor.shape_decoder.embeddings import FrequencyPositionalEmbedding
from ._vendor.shape_decoder.extract import hierarchical_extract_geometry

ZUP_TO_YUP = np.array([[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]])


class ShapeDecoder(torch.nn.Module):
    """Only embedder, post-quant projection and decoder; no VAE encoder."""
    def __init__(self, config):
        super().__init__()
        self.embedder = FrequencyPositionalEmbedding(
            num_freqs=config["embed_frequency"], logspace=True,
            input_dim=config["in_channels"], include_pi=config["embed_include_pi"])
        self.post_quant = torch.nn.Linear(config["latent_channels"], config["width_decoder"])
        self.decoder = Tripo2Decoder(
            in_channels=self.embedder.out_dim, out_channels=1, dim=config["width_decoder"],
            num_attention_heads=config["num_attention_heads"],
            num_layers=config["num_layers_decoder"], qk_norm=config["qk_norm"])

    @torch.inference_mode()
    def decode(self, latent, points, chunk_size=50000):
        latent = self.post_quant(latent)
        cache = None
        values = []
        for start in range(0, points.shape[1], chunk_size):
            query = self.embedder(points[:, start:start+chunk_size].to(latent.device)).to(latent.dtype)
            logits, cache = self.decoder(latent, query, cache)
            values.append(logits)
        return torch.cat(values, dim=1)


def load_decoder(weights: Path, device):
    config = json.loads((weights / "shape_decoder/config.json").read_text())
    decoder = ShapeDecoder(config).eval().requires_grad_(False)
    decoder.load_state_dict(load_file(str(weights / "shape_decoder/model.safetensors")), strict=True)
    return decoder.to(device=device, dtype=torch.bfloat16)


@torch.inference_mode()
def decode_mesh(latent, decoder, mean, std):
    device = next(decoder.parameters()).device
    mean = torch.as_tensor(mean, dtype=torch.float32, device=device).view(1, 1, -1)
    std = torch.as_tensor(std, dtype=torch.float32, device=device).view(1, 1, -1)
    latent = (latent[:1].float() * std + mean).to(torch.bfloat16)
    query = lambda points: decoder.decode(latent, points)
    result = hierarchical_extract_geometry(query, device,
        bounds=(-1.005, -1.005, -1.005, 1.005, 1.005, 1.005),
        dense_octree_depth=7, hierarchical_octree_depth=9, return_grid=False)
    if not result or result[0][0] is None:
        raise RuntimeError("VAE decode returned no surface")
    vertices, faces = result[0]
    mesh = trimesh.Trimesh(vertices=np.asarray(vertices, dtype=np.float32) @ ZUP_TO_YUP.T,
                           faces=faces, process=False)
    if not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
        raise RuntimeError("Invalid decoded mesh")
    return mesh

