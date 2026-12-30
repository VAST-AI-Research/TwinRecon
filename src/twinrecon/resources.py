"""Resolve local resources or assemble pinned Hugging Face model dependencies."""
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile

DEFAULT_REPOSITORY = "Jian0000/TwinRecon"
DEFAULT_ENDPOINT = "https://huggingface.co"
VGGT_FULL = "vggt/model.safetensors"
VGGT_LORA_FILES = ("vggt/base.pt", "vggt/adapter_config.json", "vggt/adapter_model.safetensors")
VGGT_MODES = ("merged", "unmerged", "commercial-unmerged")


def _relative_name(name):
    if (not isinstance(name, str) or not name or "\\" in name
            or PurePosixPath(name).is_absolute()
            or any(part in (".", "..") for part in name.split("/"))
            or str(PurePosixPath(name)) != name):
        raise ValueError("Model resource filenames must be normalized relative paths")
    return name


def _digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _matches(path, expected, *, checksum=False):
    return (path.is_file() and path.stat().st_size == expected["size"]
            and (not checksum or _digest(path) == expected["sha256"]))


def _assemble(snapshot, *, token, local_files_only, cache_dir, endpoint, dinov3_directory):
    from huggingface_hub import constants, hf_hub_download

    manifest = json.loads((snapshot / "manifest.json").read_text())
    dependencies = json.loads((snapshot / "dependencies.json").read_text())
    if manifest.get("format_version") != 1 or dependencies.get("format_version") != 1:
        raise ValueError("Unsupported model-resource format")
    resources = manifest.get("files")
    if not isinstance(resources, dict) or not resources:
        raise ValueError("Missing model-resource inventory")
    for name, details in resources.items():
        _relative_name(name)
        if (not isinstance(details, dict)
                or not isinstance(details.get("size"), int) or details["size"] < 0
                or not isinstance(details.get("sha256"), str)
                or not re.fullmatch(r"[0-9a-f]{64}", details.get("sha256", ""))):
            raise ValueError("Invalid model-resource checksum or size")
    sources = {}
    for dependency in dependencies.get("dependencies", []):
        repo_id, pinned = dependency["repo_id"], dependency["revision"]
        if not re.fullmatch(r"[^/\\\s]+/[^/\\\s]+", repo_id):
            raise ValueError("Invalid dependency repository")
        if not re.fullmatch(r"[0-9a-f]{40}", pinned):
            raise ValueError("Dependencies must use fixed commit revisions")
        for remote_name, details in dependency["files"].items():
            _relative_name(remote_name)
            local_name = _relative_name(details["local_path"])
            if local_name in sources or local_name not in resources:
                raise ValueError("Duplicate or undeclared model dependency")
            expected = resources[local_name]
            if any(details.get(key) != expected[key] for key in ("sha256", "size")):
                raise ValueError("Dependency checksum disagrees with the resource manifest")
            sources[local_name] = (dependency, remote_name)

    identity = json.dumps([manifest, dependencies], sort_keys=True).encode()
    key = hashlib.sha256(identity).hexdigest()
    cache = Path(cache_dir) if cache_dir is not None else Path(constants.HF_HUB_CACHE)
    parent = cache.expanduser() / "twinrecon" / "assembled"
    assembled = parent / key
    # This directory is created only after all resources pass their full checksum.
    if ((assembled / "manifest.json").is_file()
            and all(_matches(assembled / name, record) for name, record in resources.items())):
        return assembled.resolve()
    if assembled.exists():
        raise ValueError("Incomplete assembled model cache; select a fresh cache directory")
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="prepare-", dir=parent) as temporary:
        staged = Path(temporary) / "weights"
        staged.mkdir()
        for name, expected in resources.items():
            if name in sources:
                dependency, remote_name = sources[name]
                if dependency.get("component") == "DINOv3" and dinov3_directory is not None:
                    original = Path(dinov3_directory).expanduser() / remote_name
                else:
                    original = Path(hf_hub_download(
                        repo_id=dependency["repo_id"], filename=remote_name,
                        revision=dependency["revision"], token=token,
                        local_files_only=local_files_only, cache_dir=cache_dir,
                        endpoint=endpoint,
                    ))
            else:
                original = snapshot / name
            if not _matches(original, expected, checksum=True):
                raise ValueError(f"Missing or invalid model resource: {name}")
            destination = staged / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(original.resolve(), destination)
            except OSError:
                shutil.copyfile(original, destination)
        (staged / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        for name in ("dependencies.json", "model_config.json"):
            original = snapshot / name
            if original.is_file():
                shutil.copyfile(original, staged / name)
        try:
            staged.rename(assembled)
        except OSError:
            # A concurrent reader may have completed the same immutable bundle.
            if not ((assembled / "manifest.json").is_file()
                    and all(_matches(assembled / name, record) for name, record in resources.items())):
                raise
    return assembled.resolve()


def resolve_weights(source=DEFAULT_REPOSITORY, *, token=None, revision=None,
                    local_files_only=False, cache_dir=None, endpoint=DEFAULT_ENDPOINT,
                    dinov3_directory=None):
    path = Path(source).expanduser()
    if path.is_dir():
        return path.resolve()
    if isinstance(source, Path) or path.is_absolute() or str(source).startswith((".", "~")) or str(source).count("/") != 1:
        raise FileNotFoundError("Local model-resource directory does not exist")
    # Authentication belongs to the caller or the standard HF environment.
    # Credentials are never serialized into manifests or assembled resources.
    from huggingface_hub import snapshot_download
    result = snapshot_download(repo_id=str(source), repo_type="model", token=token,
        revision=revision, local_files_only=local_files_only,
        cache_dir=cache_dir, endpoint=endpoint,
        allow_patterns=["README.md", "licenses/*.txt", "manifest.json", "dependencies.json",
                        "model_config.json", "twin/*.safetensors", "vggt/*.safetensors",
                        "vggt/*.pt", "vggt/adapter_config.json",
                        "dinov3/*.safetensors", "dinov3/*.json", "dinov3/*.md",
                        "shape_decoder/*.safetensors", "shape_decoder/config.json"])
    snapshot = Path(result).resolve()
    if not (snapshot / "dependencies.json").is_file():
        return snapshot
    return _assemble(snapshot, token=token, local_files_only=local_files_only,
                     cache_dir=cache_dir, endpoint=endpoint,
                     dinov3_directory=dinov3_directory)
