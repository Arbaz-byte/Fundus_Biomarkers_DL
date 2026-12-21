"""Tests for fundus.cue_test."""
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from fundus import cue_test as ct
from fundus.caching import cache_images
from synthetic import make_dataset


def test_dark_statistics_values_and_input_types(tmp_path):
    array = np.full((10, 10, 3), 100, dtype=np.uint8)
    array[:2] = 0          # two dark rows
    array[:, :1] = 0       # one dark column
    dark, bars = ct.dark_statistics(array)
    assert dark == pytest.approx((2 * 10 + 8) / 100)
    assert bars == pytest.approx(2 / 10 + 1 / 10)
    path = tmp_path / "a.png"
    Image.fromarray(array).save(path)
    assert ct.dark_statistics(path) == (dark, bars)
    assert ct.dark_statistics(np.zeros((4, 4, 3), np.uint8)) == (1.0, 2.0)
    assert ct.dark_statistics(array, threshold=200)[0] == 1.0


def test_source_labels_top_k_and_other():
    res = pd.Series(["a"] * 5 + ["b"] * 3 + ["c"] * 2 + ["d"])
    out = ct.source_labels(res, top_k=2)
    assert list(out.unique()) == ["a", "b", "other"] and (out == "other").sum() == 3


def test_parse_locked_model():
    params = ct.parse_locked_model("HistGradientBoosting (leaves=50, lr=0.1, iter=200)")
    assert params == {"max_leaf_nodes": 50, "learning_rate": 0.1, "max_iter": 200}
    assert ct.locked_classifier(params).max_iter == 200
    with pytest.raises(ValueError):
        ct.parse_locked_model("logistic regression")


def test_grouped_splits_keep_groups_together_and_cover_rows():
    y = np.repeat([0, 1], 50)
    groups = np.repeat(np.arange(50), 2)
    splits = ct.grouped_splits(y, groups, 5, seed=1)
    seen = np.concatenate([s for _, s in splits])
    assert sorted(seen) == list(range(100))
    for fit, score in splits:
        assert not set(groups[fit]) & set(groups[score])
    assert [list(s) for _, s in ct.grouped_splits(y, groups, 5, 1)] == [list(s) for _, s in splits]


def synthetic_features(n=240, seed=0):
    rng = np.random.default_rng(seed)
    source = rng.integers(0, 3, n)
    grade = rng.integers(0, 5, n)
    frame = pd.DataFrame({"a": source + rng.normal(0, 0.2, n), "b": rng.normal(size=n), "res": np.array(["x", "y", "z"])[source]})
    return frame, source, grade


def test_source_test_finds_planted_signal_and_grade_test_finds_none():
    frame, source, grade = synthetic_features()
    groups = np.arange(len(frame))
    factory = lambda: ct.locked_classifier({"max_leaf_nodes": 5, "learning_rate": 0.1, "max_iter": 30})
    splits = ct.grouped_splits(source, groups, 4)
    results, preds = ct.source_test({"signal": (frame, ["a"]), "noise": (frame, ["b"])}, source, splits, factory)
    scores = results.set_index("features")["balanced_accuracy_mean"]
    assert scores["signal"] > 0.9 and scores["noise"] < 0.55
    assert (preds["signal"] >= 0).all()
    grades = ct.grade_test({"noise": (frame, ["a", "b"])}, grade, ct.grouped_splits(grade, groups, 4), factory)
    assert abs(grades.loc[0, "cv_qwk_mean"]) < 0.2 and grades.loc[0, "n"] == len(frame)


def test_confusion_table_rows_sum_to_one():
    table = ct.confusion_table([0, 0, 1, 1], [0, 1, 1, 1], ["a", "b"])
    assert table.loc["a"].tolist() == [0.5, 0.5] and table.loc["b"].tolist() == [0.0, 1.0]


def test_within_source_qwk_filters_small_and_single_grade_sources():
    rng = np.random.default_rng(0)
    n = 300
    frame = pd.DataFrame({"a": rng.normal(size=n)}, index=np.arange(n) + 1000)   # non-default index on purpose
    y = rng.integers(0, 5, n)
    res = pd.Series(["big"] * 250 + ["tiny"] * 50, index=frame.index)
    out = ct.within_source_qwk(frame, ["a"], res, y, np.arange(n))
    assert list(out["resolution"]) == ["big"] and out.loc[0, "n"] == 250
    y_one = np.zeros(n, dtype=int)
    assert ct.within_source_qwk(frame, ["a"], res, y_one, np.arange(n)).empty


def test_profile_cached_images_uses_manifest_thresholds(tmp_path):
    manifest, root = make_dataset(tmp_path / "src")
    from fundus.caching import index_raw_images
    records = cache_images(manifest, index_raw_images(root, "*_images/*.png"), tmp_path / "cache", size=64)
    profile = ct.profile_cached_images(tmp_path / "cache", records)
    assert list(profile["image_id"]) == list(records["image_id"])
    for column in ("width", "fov_area_fraction", "dark_fraction_after", "bar_fraction_after", "blur_laplacian_variance"):
        assert column in profile.columns
    assert (profile["width"] == 64).all()
    parallel = ct.profile_cached_images(tmp_path / "cache", records, n_jobs=2)
    pd.testing.assert_frame_equal(profile.drop(columns="image_path"), parallel.drop(columns="image_path"))
