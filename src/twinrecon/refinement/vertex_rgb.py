"""Export original decoded topology with sampled base RGB, without UV baking."""
import numpy as np


def to_glb(*, vertices, faces, attr_volume, coords, attr_layout, aabb,
           grid_size, chunk_size=131072, **unused):
    import torch
    import trimesh
    import cumesh
    from flex_gemm.ops.grid_sample import grid_sample_3d
    nv, nf = len(vertices), len(faces)
    if not nv or not nf:
        raise ValueError("Pixal3D decoded an empty Mesh")
    bounds = torch.as_tensor(aabb, dtype=torch.float32, device=coords.device)
    sizes = [grid_size] * 3 if isinstance(grid_size, int) else list(grid_size)
    sizes = [int(size) for size in sizes]
    spacing = (bounds[1] - bounds[0]) / torch.tensor(sizes, device=coords.device)
    sparse = torch.cat([torch.zeros_like(coords[:, :1]), coords], dim=-1)
    shape = torch.Size([1, attr_volume.shape[1], *sizes])
    rgba = np.full((nv, 4), 255, dtype=np.uint8)
    with torch.no_grad():
        for start in range(0, nv, chunk_size):
            position = vertices[start:start + chunk_size]
            attributes = grid_sample_3d(attr_volume, sparse, shape=shape,
                grid=((position - bounds[0]) / spacing).reshape(1, -1, 3), mode="trilinear")
            rgb = attributes[..., attr_layout["base_color"]].reshape(-1, 3)
            if not torch.isfinite(rgb).all():
                raise ValueError("Nonfinite decoded vertex color")
            rgba[start:start + len(position), :3] = np.clip(
                rgb.detach().float().cpu().numpy() * 255, 0, 255).astype(np.uint8)
    normal_mesh = cumesh.CuMesh()
    normal_mesh.init(vertices, faces)
    normal_mesh.compute_vertex_normals()
    normals = torch.nan_to_num(normal_mesh.read_vertex_normals())
    length = torch.linalg.vector_norm(normals, dim=-1, keepdim=True)
    normals /= length.clamp_min(1e-12)
    normals[length[:, 0] <= 1e-12] = normals.new_tensor([0, 0, 1])
    v = vertices.detach().float().cpu().numpy()
    n = normals.detach().float().cpu().numpy()
    f = faces.detach().cpu().numpy()
    v = np.stack([v[:, 0], v[:, 2], -v[:, 1]], axis=1)
    n = np.stack([n[:, 0], n[:, 2], -n[:, 1]], axis=1)
    result = trimesh.Trimesh(vertices=v, faces=f, vertex_normals=n,
                             vertex_colors=rgba, process=False)
    if len(result.vertices) != nv or not np.array_equal(result.faces, f):
        raise RuntimeError("Vertex export changed the decoded topology")
    return result
