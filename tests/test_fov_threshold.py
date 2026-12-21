"""Tests for fundus.features.fov_threshold using small synthetic fundus-like images."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fundus.features import fov_threshold as ft  # noqa: E402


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


def test_resolution_label():
    frame = pd.DataFrame({"width": [2588, 640], "height": [1958, 480]})
    assert list(ft.resolution_label(frame)) == ["2588x1958", "640x480"]


def test_expected_circle_area_matches_geometry():
    assert ft.expected_circle_area(1958, 2588) == pytest.approx(0.5942, abs=1e-3)
    assert ft.expected_circle_area(100, 100) == pytest.approx(np.pi / 4)
    assert ft.expected_circle_area(100, 200) == ft.expected_circle_area(200, 100)  # symmetric in orientation


def test_corner_stats_values_and_validation():
    small = make_fundus(corner=14)
    stats = ft.corner_stats(small)
    assert 11 <= stats["corner_median"] <= 17
    assert stats["corner_spread"] <= 3
    assert stats["corner_p95"] >= stats["corner_median"]
    dark = ft.corner_stats(make_fundus(corner=0))
    assert dark["corner_median"] == 0
    with pytest.raises(ValueError):
        ft.corner_stats(np.zeros((10, 10), dtype=np.uint8))
    with pytest.raises(ValueError):
        ft.corner_stats(small, patch_fraction=0.9)


def test_corner_stats_uses_brightest_channel_and_each_corner():
    small = np.zeros((100, 100, 3), dtype=np.uint8)
    small[:5, :5, 2] = 30  # only the blue channel of the top-left patch is lit
    stats = ft.corner_stats(small)
    assert stats["corner_tl"] == 30 and stats["corner_br"] == 0
    assert stats["corner_spread"] == 30


def test_padding_fraction():
    assert ft.padding_fraction(1958, 2588) == pytest.approx(1 - 1958 / 2588)
    assert ft.padding_fraction(300, 300) == 0.0
    assert ft.padding_fraction(200, 300) == ft.padding_fraction(300, 200)


def test_mask_geometry_black_image_and_crop_padding():
    black = np.zeros((100, 160, 3), dtype=np.uint8)
    assert ft.mask_geometry(black, 10) == (0.0, ft.padding_fraction(100, 160))
    small = make_fundus(corner=0)  # 392x516 frame, disc diameter ~ frame height
    area, pad = ft.mask_geometry(small, 10)
    assert area == ft.mask_area(small, 10)
    assert pad < 0.05  # cropping to the disc leaves an almost square box
    _, pad_full = ft.mask_geometry(make_fundus(corner=14), 10)  # saturated: crop is the whole frame
    assert pad_full == pytest.approx(ft.padding_fraction(392, 516))


def test_mask_area_is_zero_for_black_image():
    assert ft.mask_area(np.zeros((200, 200, 3), dtype=np.uint8), 10) == 0.0


def test_threshold_10_saturates_but_higher_threshold_recovers_circle():
    small = make_fundus(corner=14)  # corners are dark, just above 10
    assert ft.mask_area(small, 10) >= 0.99
    area = ft.mask_area(small, 30)
    assert area == pytest.approx(ft.expected_circle_area(*small.shape[:2]), abs=0.04)


def test_clean_background_is_stable_across_thresholds():
    small = make_fundus(corner=0)
    base = ft.mask_area(small, 10)
    for threshold in (15, 20, 30):
        assert abs(ft.mask_area(small, threshold) - base) / base < 0.02


def test_per_image_threshold_dark_uniform_corners():
    stats = ft.corner_stats(make_fundus(corner=14))
    threshold, eligible = ft.per_image_threshold(stats)
    assert eligible and threshold > 14 and threshold < 40


def test_per_image_threshold_is_noop_for_black_corners():
    threshold, eligible = ft.per_image_threshold(ft.corner_stats(make_fundus(corner=0)))
    assert eligible and threshold == ft.BASE_THRESHOLD


def test_per_image_threshold_refuses_bright_or_uneven_corners():
    bright = ft.corner_stats(np.full((100, 100, 3), 90, dtype=np.uint8))  # retina fills the frame
    assert ft.per_image_threshold(bright) == (ft.BASE_THRESHOLD, False)
    uneven = {"corner_tl": 5, "corner_tr": 5, "corner_bl": 5, "corner_br": 30, "corner_spread": 25, "corner_p95": 30}
    assert ft.per_image_threshold(uneven) == (ft.BASE_THRESHOLD, False)


def test_profile_image_and_profile_table(tmp_path):
    for name, corner in (("sat", 14), ("ctl", 0)):
        Image.fromarray(make_fundus(corner=corner)).save(tmp_path / f"{name}.png")
    rows = pd.DataFrame({"image_id": ["sat", "ctl"],
                         "image_path": [str(tmp_path / "sat.png"), str(tmp_path / "ctl.png")],
                         "group": ["saturated", "control"]})
    profile = ft.profile_table(rows)
    assert {"area_t10", "area_t50", "area_rule", "rule_threshold", "corner_p95"} <= set(profile.columns)
    sat, ctl = profile.set_index("image_id").loc["sat"], profile.set_index("image_id").loc["ctl"]
    assert sat["area_t10"] >= 0.99 and sat["area_rule"] < 0.9
    assert sat["pad_rule"] < sat["pad_t10"]  # fixing the mask removes padding bars
    assert ctl["area_rule"] == pytest.approx(ctl["area_t10"])
    assert list(profile["image_id"]) == ["sat", "ctl"]


def test_profile_table_raises_on_missing_file(tmp_path):
    rows = pd.DataFrame({"image_id": ["x"], "image_path": [str(tmp_path / "nope.png")], "group": ["g"]})
    with pytest.raises(FileNotFoundError):
        ft.profile_table(rows)


def _metadata():
    rows = []
    for index in range(40):
        rows.append({"image_id": f"a{index}", "width": 2588, "height": 1958, "fov_saturated": index < 10,
                     "fov_area_fraction": 1.0 if index < 10 else 0.8, "brightness_mean": 30 + index})
    for index in range(6):
        rows.append({"image_id": f"b{index}", "width": 1050, "height": 1050, "fov_saturated": False,
                     "fov_area_fraction": 0.8, "brightness_mean": 40 + index})
    for index in range(3):
        rows.append({"image_id": f"c{index}", "width": 640, "height": 480, "fov_saturated": True,
                     "fov_area_fraction": 1.0, "brightness_mean": 60})
    rows.append({"image_id": "near", "width": 1050, "height": 1050, "fov_saturated": False,
                 "fov_area_fraction": 0.97, "brightness_mean": 1})  # near-saturated: never a control
    frame = pd.DataFrame(rows)
    frame["resolution"] = ft.resolution_label(frame)
    return frame


def test_select_controls_rules():
    metadata = _metadata()
    controls = ft.select_controls(metadata, n_focus=10, n_other=4, n_dark=2, seed=1)
    assert controls["image_id"].is_unique
    assert not controls["fov_saturated"].any()
    assert (controls["fov_area_fraction"] < 0.95).all()
    assert "near" not in set(controls["image_id"])
    kinds = controls["control_kind"].value_counts()
    assert kinds["same camera"] == 10 and kinds["other camera"] <= 4 and kinds["dark retina"] == 2
    assert (controls.loc[controls["control_kind"] == "same camera", "resolution"] == "2588x1958").all()
    again = ft.select_controls(metadata, n_focus=10, n_other=4, n_dark=2, seed=1)
    pd.testing.assert_frame_equal(controls, again)  # reproducible


def test_select_controls_needs_columns():
    with pytest.raises(KeyError):
        ft.select_controls(pd.DataFrame({"image_id": ["a"]}))


def _profile_for_rules():
    sat = pd.DataFrame({
        "area_t10": [1.0] * 4, "area_t15": [1.0, 0.6, 0.6, 1.0], "area_t20": [0.6] * 4,
        "area_t30": [0.6] * 4, "area_t40": [0.6] * 4, "area_t50": [0.6] * 4, "area_rule": [0.6, 0.6, 0.6, 1.0]})
    ctl = pd.DataFrame({
        "area_t10": [0.8, 0.8], "area_t15": [0.8, 0.8], "area_t20": [0.8, 0.8],
        "area_t30": [0.79, 0.8], "area_t40": [0.7, 0.8], "area_t50": [0.4, 0.8], "area_rule": [0.8, 0.8]})
    return sat, ctl


def test_evaluate_rules_counts_and_tolerance():
    sat, ctl = _profile_for_rules()
    table = ft.evaluate_rules(sat, ctl, tolerance=0.02).set_index("candidate")
    assert table.loc["global t=10", "rescued"] == 0 and not table.loc["global t=10", "passes_numeric"]
    assert table.loc["global t=15", "rescued"] == 2
    assert table.loc["global t=20", "passes_numeric"]
    assert table.loc["global t=30", "controls_over_tolerance"] == 0  # 0.79 vs 0.8 is 1.25 %
    assert not table.loc["global t=40", "passes_numeric"]  # 12.5 % change
    assert table.loc["global t=50", "control_max_change_pct"] == pytest.approx(50.0)
    assert table.loc["per-image rule", "saturated_remaining"] == 1
    assert table.loc["per-image rule", "passes_numeric"]


def test_sweep_table_shape_and_saturated_count():
    sat, ctl = _profile_for_rules()
    profile = pd.concat([sat.assign(group="saturated"), ctl.assign(group="control")], ignore_index=True)
    table = ft.sweep_table(profile)
    assert len(table) == 2 * len(ft.THRESHOLDS)
    row = table[(table["group"] == "saturated") & (table["threshold"] == 10)].iloc[0]
    assert row["images"] == 4 and row["saturated"] == 4
    row = table[(table["group"] == "saturated") & (table["threshold"] == 20)].iloc[0]
    assert row["saturated"] == 0 and row["area_median"] == pytest.approx(0.6)


def test_mask_status_cases():
    assert ft.mask_status(1.0, 0.91) == "rescued"
    assert ft.mask_status(1.0, 1.0) == "full_frame"
    assert ft.mask_status(0.91, 0.91) == "ok"
    assert ft.mask_status(0.98, 0.90) == "ok"  # near-saturated, never flagged


def test_decide_mask_rescues_dark_corner_image():
    rgb = make_fundus(corner=14)
    decision = ft.decide_mask(rgb)
    assert decision["status"] == "rescued" and decision["eligible"]
    assert decision["threshold"] > ft.BASE_THRESHOLD
    assert decision["area_base"] >= 0.99 > decision["area_rule"]
    assert decision["padding_rule"] < ft.padding_fraction(*rgb.shape[:2])


def test_decide_mask_leaves_clean_image_alone():
    decision = ft.decide_mask(make_fundus(corner=0))
    assert decision["status"] == "ok" and decision["threshold"] == ft.BASE_THRESHOLD
    assert decision["area_rule"] == decision["area_base"]


def test_decide_mask_flags_full_frame_image():
    rgb = make_fundus(corner=60, radius=400, retina=(150, 90, 50))  # retina reaches every corner
    decision = ft.decide_mask(rgb)
    assert decision["status"] == "full_frame" and not decision["eligible"]
    assert decision["threshold"] == ft.BASE_THRESHOLD


def test_preprocess_with_rule_matches_preprocess_basic_at_chosen_threshold():
    from fundus.preprocessing import preprocess_basic
    for corner in (0, 14):
        rgb = make_fundus(corner=corner)
        out, decision = ft.preprocess_with_rule(rgb, size=64)
        assert out.shape == (64, 64, 3) and out.dtype == np.uint8
        np.testing.assert_array_equal(out, preprocess_basic(rgb, size=64, black_threshold=decision["threshold"]))
    saturated = make_fundus(corner=14)
    baseline = preprocess_basic(saturated, size=64)  # threshold 10: crop is a no-op, padding bars stay
    assert not np.array_equal(ft.preprocess_with_rule(saturated, size=64)[0], baseline)


def test_preprocess_with_rule_rejects_non_rgb():
    with pytest.raises(ValueError):
        ft.preprocess_with_rule(np.zeros((10, 10), dtype=np.uint8))


def test_rule_params_match_function_defaults():
    import inspect
    rule = inspect.signature(ft.per_image_threshold).parameters
    for key in ("floor", "margin", "dark_limit", "uniform_tolerance"):
        assert rule[key].default == ft.RULE_PARAMS[key]
    assert inspect.signature(ft.decide_mask).parameters["patch_fraction"].default == ft.RULE_PARAMS["patch_fraction"]
    assert inspect.signature(ft.corner_stats).parameters["patch_fraction"].default == ft.RULE_PARAMS["patch_fraction"]
