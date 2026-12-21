"""Threshold diagnostics for saturated field-of-view (FOV) masks.

``estimate_fov_mask`` marks a pixel as retina when its brightest colour channel is above
``black_threshold`` (default 10). When the frame corners are dark but not *that* dark
(vignetting, scattered light), the threshold-10 mask leaks into the corners, covers the whole
frame and the image is flagged ``fov_saturated``.

This module holds the small, label-free helpers used by notebook ``03a`` to study that problem:
corner-background statistics, a threshold sweep, control-image selection, a per-image threshold
rule and the evaluation of candidate rules. Nothing here changes ``preprocess_basic``; every
mask is still produced by ``fundus.features.image_metadata.estimate_fov_mask`` on the same
512 px working copy that the preprocessing pipeline uses, so results match the real pipeline.

No function reads diagnosis labels.
"""

from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence, Tuple, Union 

import pandas as pd
import numpy as np
from PIL import Image

from fundus.features.image_metadata import FOV_SATURATION_THRESHOLD, estimate_fov_mask
from fundus.preprocessing import MASK_REFERENCE_SIZE, _resize_for_mask, preprocess_basic


ImagePath = Union[str, Path]

# Experiment thresholds
THRESHOLDS : Tuple[int, ...] = (10, 15, 20, 30, 40, 50)
CORNER_NAMES : Tuple[str, ...] = ("tl","tr", "bl", "br")
# tl : top left (x = 0, y = 0) in image coords 
# tr : top right (x = width−1, y = 0)
# bl: bottom left (x = 0, y = height−1)
# br : bottom right (x = width−1, y = height−1)

BASE_THRESHOLD = 10
RULE_PARAMS = {
    "patch_fraction": 0.05,
    "floor": BASE_THRESHOLD,
    "margin": 3,
    "dark_limit": 40.0,
    "uniform_tolerance": 8.0,
}
STATUS_OK = "ok"                  # not saturated at the base threshold
STATUS_RESCUED = "rescued"        # saturated at t=10, mask is a proper field after the per-image rule
STATUS_FULL_FRAME = "full_frame"  # still saturated after the rule: retina (probably) fills the frame; flag only


def resolution_label(frame: pd.DataFrame) -> pd.Series:
    """Return `width x height` for every row of `frame`. """
    return frame["width"].astype(int).astype(str) + "x" + frame["height"].astype(int).astype(str)

def expected_circle_area(height: int, width: int) -> float:
    """Area fraction of a circle whose diameter equals the short side of the frame
    
    This is the area a correct mask should have when the retina spans the frame
    height and has dark left and right margins (for 2588x1958 this is about 0.59)."""
    # diameter of circle 
    d = min(height, width)
    
    # area of circle 
    a = np.pi / 4.0 * d **2 
    
    # area of frame
    f = height * width
    return float(a / f)

def corner_stats(small: np.ndarray, patch_fraction: float = 0.05) -> Dict[str, float]:
    """Brightness of the four frame corners, measured on the per-pixel maximum colour channel
    each patch should be 5 % of the image height or width
    
    Args:
        small: RGB ``uint8`` working copy of the image.
        patch_fraction: Side of each square-ish corner patch as a fraction of the image side.

    Returns:
        ``corner_tl``, ``corner_tr``, ``corner_bl``, ``corner_br`` (patch medians),
        ``corner_median`` (median of the four), ``corner_spread`` (max minus min of the four
        medians) and ``corner_p95`` (95th percentile of all corner pixels pooled).
    """
    
    if small.ndim != 3 or small.shape[2] != 3:
        raise ValueError("Expected an RGB array of shape (height, width, 3)")
    
    # must be strictly positive and at most 0.5, so the four corner patches can't overlap and cover the whole image.
    if not 0 < patch_fraction <= 0.5:
        raise ValueError("patch_fraction must be in (0, 0.5]")
    
    # Maximum over R,G and B for color image (h, w, c) axis = 2 means channel
    brightest = small.max(axis=2) # for each pixel, take the maximum across the 3 colour channels, and throw the channel axis away. "
    height, width = brightest.shape  # 2x2 matrix contain max corner chanel value(R or G or B)
    
    # how many pixels tall and wide should each corner square be ? ph : patch height(no of rows) ; pw : patch width (no of column)
    # Size corner patches 
    ph, pw = max(1, round(height * patch_fraction)), max(1, round(width * patch_fraction))

    patches = {
        "tl" : brightest[:ph, :pw],                  # top ph rows, left  pw cols
        "tr" : brightest[:ph, width - pw:],           # top ph rows, right pw cols
        "bl" : brightest[height - ph:, :pw],         # bottom ph rows, left  pw cols
        "br" : brightest[height - ph:, width - pw:], # bottom ph rows, right pw cols
    }
    
    medians = {
        name: float(np.median(patch)) for name, patch in patches.items()
    }
    values = np.array(list(medians.values()))
    pooled = np.concatenate([patch.ravel() for patch in patches.values()])
    out = {
        f"corner_{name}" : value for name, value in medians.items()
    }
    
    out["corner_median"] = float(np.median(values))
    out["corner_spread"] = float(values.max() - values.min())
    out["corner_p95"] = float(np.percentile(pooled, 95))
    return out

def padding_fraction(height: int, width: int) -> float:
    """Share of a square canvas that is padding when a ``height`` x ``width`` crop is padded to a square.

    Padding bars are black, so a large share is a possible camera fingerprint. A full 2588x1958
    frame gives 1 - 1958/2588 = 0.24.
    """
    
    side = max(height, width)
    return float(1.0 - height * width / (side * side))

def mask_geometry(small: np.ndarray, threshold: int) -> Tuple[float, float]:
    """Mask area fraction and the padding fraction of the crop that mask would produce.
    
    The crop is the bounding box of the mask, exactly as `fov_bounding_box` uses it. with
    no mask the area is 0.0 and padding is that of the uncropped frame.
    """
    
    mask = estimate_fov_mask(small, threshold)
    if not mask.any():
        return 0.0 , padding_fraction(*small.shape[:2])
    
    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    return float(mask.mean()), padding_fraction(rows[-1] - rows[0] + 1, cols[-1] - cols[0] + 1)


def mask_area(small: np.ndarray, threshold: int) ->float:
    """Fraction of the working copy classified as retina at `threshold` (0.0 if no mask)"""
    return mask_geometry(small, threshold)[0]

def per_image_threshold(stats: Dict[str, float], floor: int = BASE_THRESHOLD,
                        margin:int = 3, dark_limit: float = 40.0,
                        uniform_tolerance: float = 8.0,) -> Tuple[int, bool]:
    """Pick a threshold from the corner background of one image.

    The rule only fires when the corners are dark (every corner median at most ``dark_limit``)
    and uniform (``corner_spread`` at most ``uniform_tolerance``). Then the threshold is the
    pooled 95th-percentile corner value plus ``margin``, never below ``floor``. Otherwise the
    corners may really be retina, so the base threshold is kept and the image is not eligible.

    Returns:
        ``(threshold, eligible)``.
    """
    
    medians = [stats[f"corner_{name}"] for name in CORNER_NAMES]
    eligible = max(medians) <= dark_limit and stats["corner_spread"] <= uniform_tolerance
    if not eligible:
        return int(floor), False 
    
    return int(max(floor, np.ceil(stats["corner_p95"]) + margin)), True

def profile_image(path: ImagePath, thresholds: Sequence[int] = THRESHOLDS, 
                reference_size: int = MASK_REFERENCE_SIZE, patch_fraction: float= 0.05,) -> Dict[str, float]:
    """Corner statistics, mask area and crop padding at every threshold, and the per-image rule for one image."""
    
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"))
    small, _ = _resize_for_mask(rgb, reference_size)
    
    record : Dict[str, float] = {
        "height": rgb.shape[0],
        "width": rgb.shape[1],
    }
    stats = corner_stats(small, patch_fraction)
    record.update(stats)
    
    for threshold in thresholds:
        area, pad = mask_geometry(small, threshold)
        record[f"area_t{threshold}"] = area
        record[f"pad_t{threshold}"] = pad
    
    chosen, eligible = per_image_threshold(stats)
    record["rule_threshold"] = chosen
    record["rule_eligible"] = eligible
    record["area_rule"], record["pad_rule"] = mask_geometry(small, chosen)
    
    return record

def select_controls(metadata: pd.DataFrame, resolution_focus: str = "2588x1958",
                    n_focus: int = 30, n_other: int = 20, n_dark: int = 5,
                    seed: int = 0, max_area: float = 0.95) -> pd.DataFrame:
    """Choose control images that the threshold-10 mask already handles correctly.

    Three kinds are returned, labelled in ``control_kind``
    
    * ``same camera``: non-saturated images at ``resolution_focus`` (the resolution that holds
    most saturated images), the most informative comparison for the corner histogram;
    * ``other camera``: one random image per other resolution, round-robin until ``n_other``;
    * ``dark retina``: the images with the lowest ``brightness_mean``, to detect collapse.
    
    Candidates need ``fov_saturated`` false and ``fov_area_fraction`` below ``max_area``.
    The selection uses no diagnosis information and is reproducible for a given ``seed``.
    """
    needed = {"image_id", "resolution", "fov_saturated", "fov_area_fraction", "brightness_mean"}
    missing = needed - set(metadata.columns)
    if missing:
        raise KeyError(f"metadata is missing columns: {sorted(missing)}")
    pool = metadata.loc[~metadata["fov_saturated"].astype(bool) & (metadata["fov_area_fraction"] < max_area)]
    rng = np.random.default_rng(seed)
    
    focus_pool = pool.loc[pool["resolution"] == resolution_focus]
    focus = focus_pool.sample(n=min(n_focus, len(focus_pool)), random_state=seed).assign(control_kind="same camera")
    
    other_pool = pool.loc[(pool["resolution"] != resolution_focus) & ~pool["image_id"].isin(focus["image_id"])]
    shuffled = {res: group.sample(frac=1.0, random_state=int(rng.integers(1 << 31)))
                for res, group in other_pool.groupby("resolution")}
    picked = []
    depth = 0
    while len(picked) < n_other and any(len(group) > depth for group in shuffled.values()):
        for res in sorted(shuffled):
            if len(picked) < n_other and len(shuffled[res]) > depth:
                picked.append(shuffled[res].iloc[depth])
        depth += 1
    other = pd.DataFrame(picked).assign(control_kind="other camera") if picked else other_pool.head(0).assign(control_kind="other camera")

    used = set(focus["image_id"]) | set(other["image_id"])
    dark = pool.loc[~pool["image_id"].isin(used)].nsmallest(n_dark, "brightness_mean").assign(control_kind="dark retina")
    return pd.concat([focus, other, dark], ignore_index=True)


def profile_table(rows: pd.DataFrame, thresholds: Sequence[int] = THRESHOLDS) -> pd.DataFrame:
    """Profile every image in ``rows`` (needs ``image_id``, ``image_path``, ``group``).
    
    Columns of ``rows`` are kept; the profile columns are appended. Missing files raise
    ``FileNotFoundError`` so a broken path never silently shrinks a group.
    """
    
    records = []
    for row in rows.itertuples(index=False):
        if not Path(row.image_path).is_file():
            raise FileNotFoundError(f"image not found: {row.image_path}")
        records.append(profile_image(row.image_path, thresholds))
    
    return pd.concat([rows.reset_index(drop=True), pd.DataFrame(records)], axis=1)

def sweep_table(profile: pd.DataFrame, thresholds: Sequence[int] = THRESHOLDS, group_col: str = "group") -> pd.DataFrame:
    """Per group and threshold: image count, saturated count, median and quartile mask area."""
    rows = []
    for group, part in profile.groupby(group_col, sort=False):
        for threshold in thresholds:
            area = part[f"area_t{threshold}"]
            rows.append({
                group_col: group,
                "threshold": threshold,
                "images" : len(part),
                "saturated": int((area >= FOV_SATURATION_THRESHOLD).sum()),
                "area_median": float(area.median()),
                "area_q25": float(area.quantile(0.25)),
                "area_q75": float(area.quantile(0.75)),
            })
    return pd.DataFrame(rows)


def relative_area_change(profile: pd.DataFrame, threshold: int, base: int = BASE_THRESHOLD)-> pd.Series:
    """Absolute relative change of mask area at `threshold` against `base`, per image"""
    
    return (profile[f"area_t{threshold}"] - profile[f"area_t{base}"]).abs() / profile[f"area_t{base}"].clip(lower=1e-9)


def evaluate_rules(saturated: pd.DataFrame, controls: pd.DataFrame, thresholds: Sequence[int] = THRESHOLDS, tolerance: float = 0.02) -> pd.DataFrame:
    """Score every global threshold and the per-image rule on the two criteria that can be computed.
    
    For each candidate: how many saturated images stay saturated, how many are rescued, and how
    much the control masks move against the baseline (median and maximum relative change,
    number of controls above ``tolerance``). ``passes_numeric`` is true when at least one
    saturated image is rescued and no control moves by more than ``tolerance``. The third
    criterion, a correct circle in the overlay, is visual and is not decided here.
    """
    
    candidates = [(f"global t={t}", f"area_t{t}", t) for t in thresholds]
    candidates.append(("per-image rule", "area_rule", None))
    rows = []
    
    for name, column, threshold in candidates:
        if threshold is None:
            change = (controls[column] - controls[f"area_t{BASE_THRESHOLD}"]).abs() / controls[f"area_t{BASE_THRESHOLD}"].clip(lower=1e-9)
        else:
            change = relative_area_change(controls, threshold)
        
        still = int((saturated[column] >= FOV_SATURATION_THRESHOLD).sum())
        rescued = len(saturated) - still
        
        rows.append({
            "candidate": name,
            "saturated_remaining": still,
            "rescued": rescued,
            "rescued_percent": round(100 * rescued / max(len(saturated), 1), 1),
            "control_median_change_pct": round(100 * float(change.median()), 2),
            "control_max_change_pct": round(100 * float(change.max()), 2),
            "controls_over_tolerance": int((change > tolerance).sum()),
            "passes_numeric": bool(rescued > 0 and (change <= tolerance).all()),
        })
    return pd.DataFrame(rows)



def mask_status(area_base: float, area_rule: float, saturation: float = FOV_SATURATION_THRESHOLD) -> str:
    """Classify one image from its mask area at the base threshold and after the per-image rule.


    * ``full_frame``: the mask still covers at least ``saturation`` of the frame after the rule.
    The retina is probably cut by the frame; the image is kept and flagged, not repaired.
    * ``rescued``: saturated at the base threshold but not after the rule.
    * ``ok``: not saturated at the base threshold (and not after the rule).
    """
    if area_rule >= saturation:
        return STATUS_FULL_FRAME
    if area_base >= saturation:
        return STATUS_RESCUED
    return STATUS_OK


def decide_mask(rgb: np.ndarray, reference_size: int = MASK_REFERENCE_SIZE, patch_fraction: float = 0.05) -> Dict[str, object]:
    """Choose the mask threshold for one image and report what the choice did.

    This is the first step of the production flow for a new image. It uses pixels only, never a
    label: corner statistics on the 512 px working copy give the threshold (see
    ``per_image_threshold``); the result also holds the mask area at the base threshold and at
    the chosen one, the padding share of the resulting crop and the ``mask_status``.

    Returns:
        Dict with ``threshold``, ``eligible``, ``area_base``, ``area_rule``, ``padding_rule``,
        ``status`` and the corner statistics.
    """
    small, _ = _resize_for_mask(rgb, reference_size)
    stats = corner_stats(small, patch_fraction)
    threshold, eligible = per_image_threshold(stats)
    area_base, padding_base = mask_geometry(small, BASE_THRESHOLD)
    area_rule, padding_rule = (area_base, padding_base) if threshold == BASE_THRESHOLD else mask_geometry(small, threshold)
    return {"threshold": threshold, "eligible": eligible, "area_base": area_base, "area_rule": area_rule,
            "padding_rule": padding_rule, "status": mask_status(area_base, area_rule), **stats}


def preprocess_with_rule(rgb: np.ndarray, size: int = 256, **decide_kwargs) -> Tuple[np.ndarray, Dict[str, object]]:
    """``preprocess_basic`` with the threshold chosen per image by ``decide_mask``.
    
    Returns the ``size`` x ``size`` RGB image and the decision dict, so the caller can store
    ``threshold`` and ``status`` in the cache manifest. ``preprocessing.py`` is not modified:
    the chosen threshold is passed through its existing ``black_threshold`` argument.
    """
    decision = decide_mask(rgb, **decide_kwargs)
    return preprocess_basic(rgb, size=size, black_threshold=int(decision["threshold"])), decision

