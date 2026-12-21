"""Synthetic fundus-like images and a tiny fake dataset for tests (no real data needed)."""
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


def make_fundus(height=392, width=516, corner=0, radius=None, retina=(120, 70, 40), seed=0):
    """Disc of ``retina`` colour on a background of value ``corner`` (plus mild noise)."""
    rng = np.random.default_rng(seed)
    image = np.full((height, width, 3), corner, dtype=np.int16)
    yy, xx = np.mgrid[:height, :width]
    radius = radius if radius is not None else height / 2 - 2
    inside = (yy - height / 2) ** 2 + (xx - width / 2) ** 2 <= radius ** 2
    image[inside] = np.array(retina) + rng.integers(-8, 9, size=(inside.sum(), 3))
    if corner:
        image[~inside] += rng.integers(-2, 3, size=(int((~inside).sum()), 3))
    return np.clip(image, 0, 255).astype(np.uint8)


def make_dataset(root, specs=None, layout="flat"):
    """Write a few PNGs and return ``(manifest, source_root)``.

    ``specs`` is a list of ``(id, split, height, width, corner)``. ``layout="flat"`` writes
    ``<root>/<split>_images/<id>.png`` (the official-split layout); ``"nested"`` writes
    ``<root>/<split>_images/<split>_images/<id>.png``.
    """
    specs = specs or [
        ("aaa000000001", "train", 300, 400, 0), ("aaa000000002", "train", 300, 400, 14),
        ("aaa000000003", "val", 240, 320, 0), ("aaa000000004", "test", 240, 320, 0),
        ("aaa000000005", "train", 300, 300, 0),
    ]
    root = Path(root)
    rows = []
    for i, (image_id, split, height, width, corner) in enumerate(specs):
        folder = root / f"{split}_images" if layout == "flat" else root / f"{split}_images" / f"{split}_images"
        folder.mkdir(parents=True, exist_ok=True)
        Image.fromarray(make_fundus(height, width, corner, seed=i)).save(folder / f"{image_id}.png")
        rows.append({"id_code": image_id, "diagnosis": i % 5, "split": split})
    return pd.DataFrame(rows), root
