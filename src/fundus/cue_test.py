"""Helpers for the preprocessing cue test (notebook 03b, part B).

The question: after crop, pad and resize, can simple image statistics still (1) predict the DR grade and
(2) reveal which source (resolution family) an image came from? Labels are only used to *measure* the cue.

Cached images are profiled with each image's own mask threshold from the frozen manifest, because the
corners of a cached image stay at their original brightness and a fixed threshold would re-create the
saturated-mask problem (D-011).
"""
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, Sequence

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold

from fundus.features.image_metadata import image_metadata
from fundus.features.shortcut import GRADE_LABELS, cross_validate_pipeline, make_shortcut_pipeline

DARK_THRESHOLD = 10
PADDING_FEATURES = ["dark_fraction_after", "bar_fraction_after"]


def dark_statistics(image, threshold: int = DARK_THRESHOLD) -> tuple:
    """Dark-pixel share and share of fully dark rows + columns of an image.

    Args:
        image: Path or RGB array. A pixel is dark when its brightest channel is at most ``threshold``.

    Returns:
        ``(dark_fraction, bar_fraction)``. ``bar_fraction`` is (dark rows / rows) + (dark columns / columns): the
        padding bars that the square pad adds after cropping.
    """
    array = image if isinstance(image, np.ndarray) else np.asarray(Image.open(image).convert("RGB"))
    dark = array.max(axis=2) <= threshold
    return float(dark.mean()), float(dark.all(axis=1).mean() + dark.all(axis=0).mean())


def _profile_one(args) -> dict:
    path, threshold, size = args
    record = image_metadata(path, black_threshold=int(threshold), include_fov=True, fov_reference_size=int(size))
    record["dark_fraction_after"], record["bar_fraction_after"] = dark_statistics(path)
    return record


def profile_cached_images(cache_dir, manifest: pd.DataFrame, n_jobs: int = 1) -> pd.DataFrame:
    """Measure image statistics of every cached image, using its own ``mask_threshold``.

    Args:
        cache_dir: Frozen cache folder.
        manifest: Its ``manifest.csv`` (needs ``image_id``, ``rel_path``, ``mask_threshold``, ``size_px``).
        n_jobs: Worker processes.

    Returns:
        One row per manifest row, in manifest order: ``image_metadata`` fields plus ``dark_fraction_after`` and
        ``bar_fraction_after``. ``fov_*`` columns are measured at the cached size (no enlargement).
    """
    cache_dir = Path(cache_dir)
    jobs = [(cache_dir / r.rel_path, r.mask_threshold, r.size_px) for r in manifest.itertuples(index=False)]
    if n_jobs > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=n_jobs) as pool:
            records = list(pool.map(_profile_one, jobs, chunksize=4))
    else:
        records = [_profile_one(job) for job in jobs]
    frame = pd.DataFrame(records)
    frame["image_id"] = manifest["image_id"].to_numpy()          # file stems already match; be explicit
    return frame


def source_labels(resolutions: pd.Series, top_k: int = 6) -> pd.Series:
    """Resolution family: the ``top_k`` most common resolutions keep their name, the rest become ``"other"``."""
    top = resolutions.value_counts().head(top_k).index
    return resolutions.where(resolutions.isin(top), "other")


def grouped_splits(y, groups, n_splits: int = 5, seed: int = 42) -> list:
    """Stratified, duplicate-group-aware folds as a list of ``(fit_idx, score_idx)``."""
    y = np.asarray(y)
    return list(StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed).split(np.zeros(len(y)), y, groups))


def parse_locked_model(description: str) -> Dict[str, float]:
    """Read ``leaves, lr, iter`` from notebook 02's ``locked_model`` string (e.g. ``"... leaves=50, lr=0.1, iter=200"``).

    Raises:
        ValueError: If the string does not describe a boosting model.
    """
    match = re.search(r"leaves=(\d+), lr=([\d.]+), iter=(\d+)", description)
    if not match:
        raise ValueError(f"Locked model is not a boosting model: {description}")
    return {"max_leaf_nodes": int(match.group(1)), "learning_rate": float(match.group(2)), "max_iter": int(match.group(3))}


def locked_classifier(params: Dict[str, float], seed: int = 42) -> HistGradientBoostingClassifier:
    """The locked boosting model with notebook 02's other settings."""
    return HistGradientBoostingClassifier(min_samples_leaf=20, l2_regularization=1.0, class_weight="balanced",
                                          early_stopping=False, random_state=seed, **params)


def grade_test(feature_sets: Dict[str, tuple], y, splits, classifier_factory) -> pd.DataFrame:
    """Grouped-CV grade QWK for each feature set.

    ``feature_sets`` maps a name to ``(frame, columns)`` where ``frame`` rows are aligned with ``y``.
    Returns ``features, n_features, cv_qwk_mean, cv_qwk_std, cv_balanced_accuracy, n``.
    """
    rows = []
    for name, (frame, columns) in feature_sets.items():
        X = frame[list(columns)].astype(float).reset_index(drop=True)
        table = cross_validate_pipeline(make_shortcut_pipeline(classifier_factory(), columns), X, y, splits)
        rows.append({"features": name, "n_features": len(columns), "cv_qwk_mean": table["qwk"].mean(),
                     "cv_qwk_std": table["qwk"].std(ddof=1), "cv_balanced_accuracy": table["balanced_accuracy"].mean(),
                     "n": len(X)})
    return pd.DataFrame(rows)


def source_test(feature_sets: Dict[str, tuple], codes, splits, classifier_factory) -> tuple:
    """Grouped-CV balanced accuracy for predicting the source family, plus out-of-fold predictions.

    Returns:
        ``(results, predictions)``; ``results`` has ``features, balanced_accuracy_mean, balanced_accuracy_std``;
        ``predictions`` maps each feature-set name to its out-of-fold predicted codes (every row is scored once
        when the folds partition the data).
    """
    codes = np.asarray(codes)
    rows, predictions = [], {}
    for name, (frame, columns) in feature_sets.items():
        X = frame[list(columns)].astype(float).reset_index(drop=True)
        oof = np.full(len(codes), -1)
        scores = []
        for fit_idx, score_idx in splits:
            model = make_shortcut_pipeline(classifier_factory(), columns).fit(X.iloc[fit_idx], codes[fit_idx])
            oof[score_idx] = model.predict(X.iloc[score_idx])
            scores.append(balanced_accuracy_score(codes[score_idx], oof[score_idx]))
        predictions[name] = oof
        rows.append({"features": name, "balanced_accuracy_mean": float(np.mean(scores)),
                     "balanced_accuracy_std": float(np.std(scores, ddof=1))})
    return pd.DataFrame(rows), predictions


def confusion_table(codes, predicted, names: Sequence[str]) -> pd.DataFrame:
    """Row-normalised confusion matrix (rows = true source, columns = predicted) with readable names."""
    matrix = confusion_matrix(codes, predicted, labels=range(len(names))).astype(float)
    matrix = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
    return pd.DataFrame(matrix, index=list(names), columns=list(names))


def within_source_qwk(frame: pd.DataFrame, columns: Sequence[str], resolution: pd.Series, y, groups, seed: int = 42,
                      min_images: int = 200, min_per_grade: int = 10, min_grades: int = 3) -> pd.DataFrame:
    """Grade QWK inside each large source, where resolution can no longer separate the grades.

    Follows notebook 02 (a small boosting model, 5-fold out-of-fold predictions) but keeps duplicate groups
    together. Only resolutions with ``min_images`` images and at least ``min_grades`` grades of ``min_per_grade``
    images each are scored. Returns ``resolution, n, qwk``.
    """
    y = np.asarray(y)
    rows = []
    for name, index in resolution.groupby(resolution).groups.items():
        idx = np.asarray([frame.index.get_loc(i) for i in index])
        counts = pd.Series(y[idx]).value_counts()
        if len(idx) < min_images or (counts >= min_per_grade).sum() < min_grades:
            continue
        sub_y = y[idx]
        splits = grouped_splits(sub_y, np.asarray(groups)[idx], 5, seed)
        X = frame.iloc[idx][list(columns)].astype(float).reset_index(drop=True)
        classifier = HistGradientBoostingClassifier(max_leaf_nodes=7, learning_rate=0.05, max_iter=100, min_samples_leaf=10,
                                                    class_weight="balanced", early_stopping=False, random_state=seed)
        pred = np.full(len(idx), -1)
        for fit_idx, score_idx in splits:
            model = make_shortcut_pipeline(classifier, columns).fit(X.iloc[fit_idx], sub_y[fit_idx])
            pred[score_idx] = model.predict(X.iloc[score_idx])
        rows.append({"resolution": name, "n": len(idx),
                     "qwk": cohen_kappa_score(sub_y, pred, labels=GRADE_LABELS, weights="quadratic")})
    return pd.DataFrame(rows, columns=["resolution", "n", "qwk"]).sort_values("n", ascending=False).reset_index(drop=True)
