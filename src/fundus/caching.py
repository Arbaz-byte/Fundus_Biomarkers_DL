"""Index source fundus images and build the frozen preprocessed image cache.

The cache stores cropped, square-padded, fixed-size PNGs for the selected manifest splits in one
self-describing folder::

    data/frozen/aptos_512px_rule/
        config.json         # what built it: size, rule constants, source, splits, counts, frozen flag
        manifest.csv        # one row per image: split, rel_path, label, native size, crop box,
                            # mask threshold/status, raw fov_* measured with that threshold
        train/<id>.png
        val/<id>.png
        (test/<id>.png      # only when ``allow_test`` is set, final evaluation only)

Downstream code points at this one folder and reads ``manifest.csv``; it never needs to know the
raw layout. By default only train and validation are cached. The test split needs an explicit
opt-in. Labels are carried into the manifest for convenience but are never used by preprocessing.
"""
import json
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence

import numpy as np
import pandas as pd
from PIL import Image

from fundus.features.fov_threshold import (BASE_THRESHOLD, RULE_PARAMS, decide_mask, mask_geometry, mask_status,
                                        resolution_label)
from fundus.features.image_metadata import FOV_COLUMNS, fov_metadata
from fundus.preprocessing import MASK_REFERENCE_SIZE, _resize_for_mask, fov_bounding_box, preprocess_basic

DEFAULT_SPLITS = ("train", "val")
MASK_RULES = ("per_image", "fixed")
CACHE_VERSION = 2


def index_raw_images(raw_root, pattern: str = "*/*/*.png") -> Dict[str, Path]:
    """Build a lookup from each image ID to its file path.

    Image IDs are taken from the filename stem.

    Args:
        raw_root: Root directory containing the source images.
        pattern: Glob pattern, relative to ``raw_root``. The default ``"*/*/*.png"`` matches the
            nested Kaggle layout ``<root>/<partition>_images/<partition>_images/<id>.png``; use
            ``"*_images/*.png"`` for the flat official-split layout
            ``<root>/<partition>_images/<id>.png``.

    Returns:
        Dict mapping file stem to ``Path``; empty when nothing matches.

    Raises:
        ValueError: If two matched files share a stem.
    """
    index: Dict[str, Path] = {}
    for path in sorted(Path(raw_root).glob(pattern)):
        if path.stem in index:
            raise ValueError(f"Image ID appears in more than one folder: {path.stem}")
        index[path.stem] = path
    return index


def frozen_dir_name(size: int, mask_rule: str = "per_image", limit: int = 0) -> str:
    """Folder name of a frozen cache, e.g. ``aptos_512px_rule`` (``_t10`` for a fixed threshold).

    A dry run (``limit`` > 0) gets a ``_dryrun`` suffix so it can never be mistaken for the real cache.
    """
    suffix = "rule" if mask_rule == "per_image" else "t10"
    return f"aptos_{int(size)}px_{suffix}" + ("_dryrun" if limit > 0 else "")


def _decide(rgb: np.ndarray, mask_rule: str, black_threshold: int) -> Dict[str, object]:
    """Mask decision for one image: per-image rule (D-011) or one fixed threshold."""
    if mask_rule == "per_image":
        return decide_mask(rgb)
    small, _ = _resize_for_mask(rgb, MASK_REFERENCE_SIZE)
    area_base, _ = mask_geometry(small, BASE_THRESHOLD)
    area_rule, _ = mask_geometry(small, black_threshold)
    return {"threshold": int(black_threshold), "eligible": False, "area_base": area_base, "area_rule": area_rule,
            "status": mask_status(area_base, area_rule)}


def process_image(source_path, out_path, size: int, mask_rule: str = "per_image", black_threshold: int = 10,
                overwrite: bool = False, fov_columns: bool = True) -> Dict[str, object]:
    """Decode one source image, choose its mask threshold, save the cached PNG, return its record.

    The record holds everything the manifest needs from the source pixels. Existing cache files are
    kept unless ``overwrite``; the record is always recomputed from the source.
    """
    started = time.perf_counter()
    with Image.open(source_path) as image:
        rgb = np.asarray(image.convert("RGB"))
    height, width = rgb.shape[:2]

    decision = _decide(rgb, mask_rule, black_threshold)
    threshold = int(decision["threshold"])
    box = fov_bounding_box(rgb, threshold)

    out_path = Path(out_path)
    if overwrite or not out_path.exists():
        out_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(preprocess_basic(rgb, size=size, black_threshold=threshold)).save(out_path)

    if box is None:
        top = bottom = left = right = -1
        crop_fraction = padding = source_side = float("nan")
    else:
        top, bottom, left, right = box
        box_h, box_w = bottom - top, right - left
        crop_fraction = box_h * box_w / (height * width)
        padding = 1.0 - box_h * box_w / max(box_h, box_w) ** 2
        source_side = float(max(box_h, box_w))

    record = {
        "native_width": width, "native_height": height, "mask_found": box is not None,
        "crop_top": top, "crop_bottom": bottom, "crop_left": left, "crop_right": right,
        "crop_fraction": crop_fraction, "padding_fraction": padding, "source_side_px": source_side,
        "upscaled": bool(source_side < size) if box is not None else False,
        "mask_threshold": threshold, "mask_rule_eligible": bool(decision["eligible"]),
        "mask_status": decision["status"], "area_base": decision["area_base"], "area_rule": decision["area_rule"],
    }
    if fov_columns:
        record.update(fov_metadata(rgb, black_threshold=threshold))
    record["seconds"] = time.perf_counter() - started
    return record


def _worker(args):
    """Top-level pool target (must be picklable)."""
    return process_image(*args)


def cache_images(manifest: pd.DataFrame, raw_index: Dict[str, Path], out_dir, size: int = 512,
                splits: Sequence[str] = DEFAULT_SPLITS, mask_rule: str = "per_image", black_threshold: int = 10,
                overwrite: bool = False, allow_test: bool = False, limit: int = 0, progress: bool = False,
                n_jobs: int = 1, carry_columns: Sequence[str] = ("diagnosis",), fov_columns: bool = True,
                ) -> pd.DataFrame:
    """Preprocess the selected manifest images into ``out_dir/<split>/<id>.png``.

    Rows are filtered to ``splits`` and sorted by ``(split, id_code)``. Each image is processed by
    ``process_image``: the mask threshold comes from the per-image rule (``mask_rule="per_image"``)
    or is the fixed ``black_threshold`` (``"fixed"``).

    Args:
        manifest: DataFrame with ``id_code`` and ``split`` (plus any ``carry_columns``).
        raw_index: ``image_id -> source path``, usually from ``index_raw_images``.
        out_dir: Cache folder; created if missing. Images go into ``<split>`` sub-folders.
        size: Output side length in pixels (default 512).
        splits: Splits to process; default ``("train", "val")``.
        mask_rule: ``"per_image"`` (D-011) or ``"fixed"``.
        black_threshold: Threshold for ``"fixed"``; ignored by ``"per_image"``.
        overwrite: Replace existing cache files.
        allow_test: Permit the ``"test"`` split (final evaluation only).
        limit: If positive, process only the first N rows after sorting (dry run).
        progress: Show a tqdm bar when available.
        n_jobs: Worker processes; 1 runs in-process.
        carry_columns: Manifest columns copied into the result when present (labels, group ids).
        fov_columns: Also store raw ``fov_*`` measurements taken at each image's own threshold.

    Returns:
        One row per image: ``image_id, split, rel_path, size_px`` + the carried columns + the fields of
        ``process_image`` (+ ``fov_*``) and ``seconds``.

    Raises:
        KeyError: Missing ``id_code``/``split`` column.
        ValueError: ``"test"`` selected without ``allow_test``, unknown ``mask_rule``, or bad ``size``.
        FileNotFoundError: A selected ID has no source image.
    """
    splits = tuple(splits)
    if mask_rule not in MASK_RULES:
        raise ValueError(f"mask_rule must be one of {MASK_RULES}, got {mask_rule!r}")
    if size <= 0:
        raise ValueError("size must be positive")
    if "test" in splits and not allow_test:
        raise ValueError("The test partition is sealed; pass allow_test=True only for the final evaluation.")

    rows = manifest[manifest["split"].isin(splits)].sort_values(["split", "id_code"])
    if limit > 0:
        rows = rows.head(limit)
    missing = sorted(set(rows["id_code"]) - raw_index.keys())
    if missing:
        raise FileNotFoundError(f"{len(missing)} manifest IDs have no PNG, e.g. {missing[:5]}")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    carried = [c for c in carry_columns if c in rows.columns]
    jobs = [(raw_index[r.id_code], out_dir / r.split / f"{r.id_code}.png", size, mask_rule, black_threshold,
            overwrite, fov_columns) for r in rows.itertuples(index=False)]

    if n_jobs > 1 and len(jobs) > 1:
        pool = ProcessPoolExecutor(max_workers=n_jobs)
        results: Iterable = pool.map(_worker, jobs, chunksize=4)
    else:
        pool = None
        results = (process_image(*job) for job in jobs)
    if progress:
        try:
            from tqdm.auto import tqdm
            results = tqdm(results, total=len(jobs), desc=f"Caching {size}px")
        except ImportError:
            pass
    try:
        measured = list(results)
    finally:
        if pool is not None:
            pool.shutdown()

    records = []
    for (_, row), rec in zip(rows.iterrows(), measured):
        head = {"image_id": row["id_code"], "split": row["split"],
                "rel_path": f"{row['split']}/{row['id_code']}.png", "size_px": int(size)}
        head.update({c: row[c] for c in carried})
        records.append({**head, **rec})
    out = pd.DataFrame(records)
    if len(out):
        out.insert(out.columns.get_loc("native_height") + 1, "resolution",
                resolution_label(out.rename(columns={"native_width": "width", "native_height": "height"})))
    return out


def _config_signature(config: dict) -> dict:
    """The parts of a config that decide what the images look like."""
    return {key: config.get(key) for key in ("size_px", "mask_rule", "black_threshold", "rule_params", "version")}


def write_frozen_cache(manifest: pd.DataFrame, raw_index: Dict[str, Path], frozen_root, size: int = 512,
                    splits: Sequence[str] = DEFAULT_SPLITS, mask_rule: str = "per_image",
                    black_threshold: int = 10, overwrite: bool = False, allow_test: bool = False,
                    limit: int = 0, progress: bool = False, n_jobs: int = 1,
                    carry_columns: Sequence[str] = ("diagnosis",), source_root: str = "",
                    manifest_name: str = "") -> tuple:
    """Build one frozen cache folder with images, ``manifest.csv`` and ``config.json``.

    Re-running with the same settings resumes (existing PNGs are kept). Re-running into an existing
    folder with *different* settings raises ``FileExistsError`` unless ``overwrite`` is true, so a
    frozen cache cannot silently change under a trained model.

    Returns:
        ``(cache_dir, records)``.
    """
    cache_dir = Path(frozen_root) / frozen_dir_name(size, mask_rule, limit)
    config = {
        "version": CACHE_VERSION, "size_px": int(size), "mask_rule": mask_rule, "black_threshold": int(black_threshold),
        "rule_params": dict(RULE_PARAMS), "splits": list(splits), "includes_test": "test" in splits,
        "source_root": str(source_root), "split_manifest": str(manifest_name), "dry_run": limit > 0,
    }
    config_path = cache_dir / "config.json"
    if config_path.exists() and not overwrite:
        old = json.loads(config_path.read_text())
        if _config_signature(old) != _config_signature(config):
            raise FileExistsError(f"{cache_dir} was built with different settings; use overwrite=True or another size")

    records = cache_images(manifest, raw_index, cache_dir, size=size, splits=splits, mask_rule=mask_rule,
                        black_threshold=black_threshold, overwrite=overwrite, allow_test=allow_test, limit=limit,
                        progress=progress, n_jobs=n_jobs, carry_columns=carry_columns)
    records.to_csv(cache_dir / "manifest.csv", index=False)
    config.update({
        "n_images": int(len(records)), "counts_by_split": {k: int(v) for k, v in records["split"].value_counts().items()},
        "mask_status_counts": {k: int(v) for k, v in records["mask_status"].value_counts().items()},
        "manifest_columns": list(records.columns), "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "frozen": limit <= 0,
    })
    config_path.write_text(json.dumps(config, indent=2))
    return cache_dir, records


def load_frozen_cache(cache_dir) -> tuple:
    """Read ``(config, manifest)`` from a frozen cache folder and check the files are there.

    Raises:
        FileNotFoundError: Missing ``config.json``, ``manifest.csv`` or any listed image.
    """
    cache_dir = Path(cache_dir)
    config = json.loads((cache_dir / "config.json").read_text())
    manifest = pd.read_csv(cache_dir / "manifest.csv", dtype={"image_id": str})
    absent = [p for p in manifest["rel_path"] if not (cache_dir / p).exists()]
    if absent:
        raise FileNotFoundError(f"{len(absent)} cached images missing from {cache_dir}, e.g. {absent[:3]}")
    return config, manifest