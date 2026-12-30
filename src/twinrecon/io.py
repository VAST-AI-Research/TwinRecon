"""Deterministic local case discovery and portable output metadata."""
from pathlib import Path
import hashlib
import json
import math
import re


def natural_key(path):
    return [int(p) if p.isdigit() else p.lower() for p in re.split(r"(\d+)", path.name)]


def discover_cases(root: Path):
    root = root.resolve()
    if not root.is_dir():
        raise ValueError(f"Input directory does not exist: {root}")
    flat = sorted((p for p in root.iterdir() if p.suffix.lower() == ".png"), key=natural_key)
    if flat:
        matches = [re.fullmatch(r"(.+)_(\d+)", path.stem) for path in flat]
        if all(matches):
            groups = {}
            for path, match in zip(flat, matches):
                groups.setdefault(match[1], []).append((int(match[2]), path))
            candidates = []
            for name in sorted(groups, key=lambda value: natural_key(Path(value))):
                views = sorted(groups[name])
                if [index for index, _ in views] != list(range(1, len(views) + 1)):
                    raise ValueError(f"{name}: number views consecutively from 1")
                candidates.append((root / name, [path for _, path in views], root))
        elif any(matches):
            raise ValueError("Use name_1.png, name_2.png, … consistently for named image groups")
        else:
            candidates = [(root, flat, root)]
    elif (root / "images").is_dir():
        candidates = [(root, sorted((root / "images").glob("*.png"), key=natural_key), root)]
    else:
        folders = sorted(
            (p for p in root.iterdir() if p.is_dir() and (p / "images").is_dir()),
            key=natural_key,
        )
        candidates = [(case, sorted((case / "images").glob("*.png"), key=natural_key), case)
                      for case in folders]
    if not candidates:
        raise ValueError(f"No PNG input images found in {root}")
    cases = []
    for case, paths, boundary in candidates:
        if not 2 <= len(paths) <= 6:
            raise ValueError(f"{case.name}: expected 2 to 6 views, received {len(paths)}")
        resolved = [p.resolve() for p in paths]
        if len(set(resolved)) != len(paths) or any(
                not p.is_file() or not p.is_relative_to(boundary) for p in resolved):
            raise ValueError(f"Invalid or duplicate image path in {case}")
        cases.append((case, paths))
    return cases


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8*1024**2), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def check_output_path(path):
    """Check before inference/export so existing results remain unchanged."""
    path = Path(path)
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise FileExistsError(f'Refusing to overwrite existing output: {path}')
    return path


def _validate_rgba(image, name, *, require_square):
    if image.mode != 'RGBA':
        raise ValueError(f'Transparent-background RGBA image required: {name}')
    width, height = image.size
    if width <= 0 or height <= 0:
        raise ValueError(f'Positive image dimensions required: {name}')
    if require_square and width != height:
        raise ValueError(f'Square image required: {name} is {width}x{height}')
    alpha_min, alpha_max = image.getchannel('A').getextrema()
    if alpha_max == 0:
        raise ValueError(f'Alpha mask has no foreground: {name}')
    if alpha_min != 0:
        raise ValueError(f'Pre-segmented RGBA image with transparent background required: {name}')


def prepare_rgba_image(image, *, padding_ratio=0.1):
    """Copy a square cutout, or crop/pad a rectangular one without resizing.

    Returns (square PIL image, transform metadata). The 3x3 transform maps
    original [x,y,1] pixel coordinates to the prepared square. No segmentation
    or resampling is performed. Use the prepared image as the inference input.
    """
    from PIL import Image

    if not 0 < padding_ratio < 1:
        raise ValueError('padding_ratio must be between 0 and 1')
    if isinstance(image, (str, Path)):
        with Image.open(image) as source:
            prepared = source.copy()
    elif isinstance(image, Image.Image):
        prepared = image.copy()
    else:
        raise TypeError('Pass a PIL RGBA image or an image path')
    _validate_rgba(prepared, 'input', require_square=False)
    width, height = prepared.size
    crop_box, pad = (0, 0, width, height), (0, 0)
    if width != height:
        crop_box = prepared.getchannel('A').getbbox()
        cropped = prepared.crop(crop_box)
        size = math.ceil(max(cropped.size) / (1 - padding_ratio))
        pad = ((size - cropped.width) // 2, (size - cropped.height) // 2)
        prepared = Image.new('RGBA', (size, size), (0, 0, 0, 0))
        prepared.paste(cropped, pad)
    transform = dict(
        original_size_hw=[height, width], prepared_size_hw=[prepared.height, prepared.width],
        crop_box_xyxy=list(crop_box), pad_left_top=list(pad), resized=False,
        original_to_prepared=[[1, 0, pad[0] - crop_box[0]],
                              [0, 1, pad[1] - crop_box[1]], [0, 0, 1]],
    )
    return prepared, transform


def load_input_images(inputs):
    """Load ordered, segmented square RGBA images without changing their pixels."""
    from PIL import Image

    if isinstance(inputs, (str, Path, Image.Image)):
        raise TypeError('Pass an ordered sequence of 2 to 6 images or paths')
    inputs = list(inputs)
    if not 2 <= len(inputs) <= 6:
        raise ValueError(f'Expected 2 to 6 views, received {len(inputs)}')
    images, names, records = [], [], []
    seen_paths = set()
    for index, item in enumerate(inputs):
        if isinstance(item, Image.Image):
            image = item.copy()
            name = f'view_{index:03d}.png'
            record = dict(file=name, sha256=hashlib.sha256(image.tobytes()).hexdigest(), sha256_scope='rgba_pixels')
        elif isinstance(item, (str, Path)):
            path = Path(item).resolve()
            if path in seen_paths:
                raise ValueError(f'Duplicate image path: {path}')
            seen_paths.add(path)
            with Image.open(path) as source:
                image = source.copy()
            name = path.name
            record = dict(file=name, sha256=digest(path))
        else:
            raise TypeError(f'View {index} must be a PIL image or an image path')
        _validate_rgba(image, name, require_square=True)
        images.append(image)
        names.append(name)
        records.append(record)
    if len(set(names)) != len(names):
        names = [f'view_{index:03d}.png' for index in range(len(images))]
    return images, names, records
