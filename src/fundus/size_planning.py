"""Plan the cache resolution: what a given pixel size covers and what it costs.

Used by notebook 03b to choose the cache size by hand. For each candidate size it reports

* coverage: how many images have a retina box at least that large in the source (a smaller source
  has to be *up*-sampled, which adds blur that can act as a source cue),
* build time and PNG disk size, extrapolated from a small timed sample,
* memory: all cached images in RAM as uint8, and one float32 batch on the GPU/CPU,
* relative training compute (a CNN's cost grows with the pixel count, i.e. ``(size/256)**2``).

Nothing here reads labels.
"""
import time
from io import BytesIO
from typing import Dict, Iterable, Sequence

import numpy as np
import pandas as pd
from PIL import Image

from fundus.features.fov_threshold import decide_mask
from fundus.preprocessing import preprocess_basic

DEFAULT_SIZES = (256, 384, 512, 768, 1024)
REFERENCE_SIZE = 256   # compute is quoted relative to this size


def retina_source_side(meta: pd.DataFrame) -> pd.Series:
    """Longest side, in source pixels, of the retina's bounding box (from the ``fov_bbox_*`` fractions).

    This is the size that is scaled to the output; if it is below the cache size the image is up-sampled.
    Rows without a usable mask (NaN fractions) fall back to the full image's shorter side.
    """
    side = np.maximum(meta["width"] * meta["fov_bbox_width_fraction"], meta["height"] * meta["fov_bbox_height_fraction"])
    return side.fillna(meta[["width", "height"]].min(axis=1)).rename("retina_side_px")


def coverage_table(meta: pd.DataFrame, sizes: Sequence[int] = DEFAULT_SIZES) -> pd.DataFrame:
    """One row per size: how many images are cached without up-sampling, and how far the rest are stretched.

    Columns: ``size``, ``n_images``, ``n_native`` (retina side >= size), ``share_native``, ``n_upscaled``,
    ``share_upscaled``, ``median_upscale`` and ``max_upscale`` (size / retina side, over the up-sampled images only).
    """
    side = retina_source_side(meta)
    rows = []
    for size in sizes:
        factor = size / side
        up = factor[factor > 1.0]
        rows.append({
            "size": int(size), "n_images": int(len(side)), "n_native": int((factor <= 1.0).sum()),
            "share_native": float((factor <= 1.0).mean()), "n_upscaled": int(len(up)),
            "share_upscaled": float(len(up) / len(side)),
            "median_upscale": float(up.median()) if len(up) else 1.0, "max_upscale": float(up.max()) if len(up) else 1.0,
        })
    return pd.DataFrame(rows)


def coverage_by_resolution(meta: pd.DataFrame, sizes: Sequence[int] = DEFAULT_SIZES, top_k: int = 8) -> pd.DataFrame:
    """Up-sampling factor ``size / retina side`` (median per source resolution) for the ``top_k`` resolutions.

    Rows are resolutions (largest group first, with ``n``), columns are sizes; a value above 1 means up-sampled.
    """
    frame = meta.copy()
    frame["resolution"] = frame["width"].astype(int).astype(str) + "x" + frame["height"].astype(int).astype(str)
    frame["side"] = retina_source_side(frame)
    top = frame["resolution"].value_counts().head(top_k)
    table = pd.DataFrame({size: frame.groupby("resolution")["side"].median().rdiv(size) for size in sizes}).loc[top.index]
    table.insert(0, "n", top)
    return table


def memory_estimates(n_images: int, size: int, batch_size: int = 32) -> Dict[str, float]:
    """RAM for the whole cache as uint8, one float32 batch, and compute relative to 256 px.

    ``ram_all_gb``: ``n * size^2 * 3`` bytes. ``batch_gb``: ``batch * size^2 * 3 * 4`` bytes (the input tensor only;
    activations during training are several times larger). ``relative_compute``: ``(size / 256) ** 2``.
    """
    pixels = size * size * 3
    return {"ram_all_gb": n_images * pixels / 1e9, "batch_gb": batch_size * pixels * 4 / 1e9,
            "relative_compute": (size / REFERENCE_SIZE) ** 2}


def select_sample(meta: pd.DataFrame, n: int = 30, seed: int = 42) -> pd.DataFrame:
    """A small sample for timing that touches every resolution at least once (largest groups get the rest).

    Deterministic for a given ``seed``. Returns at most ``n`` rows (or all rows when there are fewer).
    """
    frame = meta.copy()
    frame["_res"] = frame["width"].astype(int).astype(str) + "x" + frame["height"].astype(int).astype(str)
    rng = np.random.default_rng(seed)
    shuffled = frame.sample(frac=1.0, random_state=int(rng.integers(0, 2 ** 31 - 1)))
    first = shuffled.groupby("_res").head(1)
    rest = shuffled.drop(first.index)
    take = first.head(n)
    if len(take) < n:
        take = pd.concat([take, rest.head(n - len(take))])
    return take.drop(columns="_res").sort_values("image_id").reset_index(drop=True)


def profile_sizes(paths: Iterable, sizes: Sequence[int] = DEFAULT_SIZES) -> pd.DataFrame:
    """Time the real pipeline on sample images, once per size.

    For each image: decode and choose the mask (``decode_decide_s``, shared by all sizes), then for each size
    preprocess + PNG-encode in memory (``process_s``, ``png_bytes``).

    Returns:
        Long table ``path, size, decode_decide_s, process_s, png_bytes``.
    """
    rows = []
    for path in paths:
        t0 = time.perf_counter()
        with Image.open(path) as image:
            rgb = np.asarray(image.convert("RGB"))
        threshold = int(decide_mask(rgb)["threshold"])
        decode_decide = time.perf_counter() - t0
        for size in sizes:
            t1 = time.perf_counter()
            out = preprocess_basic(rgb, size=int(size), black_threshold=threshold)
            buffer = BytesIO()
            Image.fromarray(out).save(buffer, format="PNG")
            rows.append({"path": str(path), "size": int(size), "decode_decide_s": decode_decide,
                        "process_s": time.perf_counter() - t1, "png_bytes": buffer.tell()})
    return pd.DataFrame(rows)


def plan_table(meta: pd.DataFrame, profile: pd.DataFrame, sizes: Sequence[int] = DEFAULT_SIZES, n_jobs: int = 4,
            batch_size: int = 32, fov_seconds: float = 0.0) -> pd.DataFrame:
    """Combine coverage, extrapolated time/disk, memory and compute into one comparison table.

    Per-image seconds come from the sample's *mean* (the cost is dominated by a few large images, so the mean,
    not the median, extrapolates correctly). ``fov_seconds`` adds the per-image cost of the raw ``fov_*``
    measurement the cache build also does. Parallel time assumes ideal scaling over ``n_jobs``.

    Columns: ``size``, ``share_native``, ``n_upscaled``, ``sec_per_image``, ``build_min_serial``, ``build_min_parallel``,
    ``disk_gb``, ``ram_all_gb``, ``batch_gb``, ``relative_compute``.
    """
    coverage = coverage_table(meta, sizes).set_index("size")
    n = len(meta)
    rows = []
    for size in sizes:
        part = profile[profile["size"] == size]
        if part.empty:
            raise ValueError(f"profile has no rows for size {size}")
        seconds = float((part["decode_decide_s"] + part["process_s"]).mean()) + fov_seconds
        memory = memory_estimates(n, size, batch_size)
        rows.append({
            "size": int(size), "share_native": coverage.loc[size, "share_native"],
            "n_upscaled": int(coverage.loc[size, "n_upscaled"]), "sec_per_image": seconds,
            "build_min_serial": seconds * n / 60.0, "build_min_parallel": seconds * n / 60.0 / max(n_jobs, 1),
            "disk_gb": float(part["png_bytes"].mean()) * n / 1e9, **memory,
        })
    return pd.DataFrame(rows)
