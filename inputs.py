"""Local image/mask inputs and optional PIE-Bench adapter."""

import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch


def pie_sample(root: Path, sample_id: str):
    records = json.loads((root / "mapping_file.json").read_text(encoding="utf-8"))
    row = records[sample_id]
    images = (root / "annotation_images").resolve()
    path = (images / row["image_path"]).resolve()
    if not path.is_relative_to(images):
        raise ValueError("Invalid dataset image path")
    image = Image.open(path).convert("RGB")
    if image.size != (512, 512):
        raise ValueError("Expected a 512 x 512 PIE-Bench image.")
    runs = row["mask"]
    pixels = np.zeros(512 * 512, dtype=np.uint8)
    for start, length in zip(runs[::2], runs[1::2], strict=True):
        if start < 0 or length < 0 or start + length > pixels.size:
            raise ValueError("Invalid mask run")
        pixels[start : start + length] = 255
    mask = pixels.reshape(512, 512)
    # Match the benchmark decoding convention at the outermost pixel.
    mask[[0, -1], :] = mask[:, [0, -1]] = 255

    def clean(key):
        return row[key].replace("[", "").replace("]", "")

    return (
        image,
        Image.fromarray(mask),
        clean("original_prompt"),
        clean("editing_prompt"),
    )


def patch_mask(mask):
    """White is editable. A 50/50 tie belongs to E."""
    binary = np.asarray(mask.convert("L")) >= 128
    if binary.shape != (512, 512):
        raise ValueError("Expected a 512 x 512 mask.")
    return torch.from_numpy(
        binary.reshape(32, 16, 32, 16).mean((1, 3)).flatten() >= 0.5
    )
