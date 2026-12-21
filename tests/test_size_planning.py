"""Tests for fundus.size_planning."""
import numpy as np
import pandas as pd
import pytest

from fundus import size_planning as sp
from synthetic import make_dataset


def meta_frame():
    return pd.DataFrame({
        "image_id": list("abcdef"), "width": [1050, 1050, 819, 819, 2588, 640], "height": [1050, 1050, 614, 614, 1958, 480],
        "fov_bbox_width_fraction": [1.0, 1.0, 0.9, 0.9, 1.0, 1.0], "fov_bbox_height_fraction": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    })


def test_retina_side_uses_larger_box_side_and_falls_back_when_nan():
    meta = meta_frame()
    side = sp.retina_source_side(meta)
    assert side.iloc[0] == 1050 and side.iloc[2] == pytest.approx(max(819 * 0.9, 614))
    meta.loc[0, ["fov_bbox_width_fraction", "fov_bbox_height_fraction"]] = np.nan
    assert sp.retina_source_side(meta).iloc[0] == 1050


def test_coverage_table_counts_and_monotonic():
    table = sp.coverage_table(meta_frame(), (256, 512, 1024)).set_index("size")
    assert table.loc[256, "n_native"] == 6 and table.loc[256, "share_native"] == 1.0
    assert table.loc[512, "n_upscaled"] == 0                          # smallest retina side is 640
    assert table["n_upscaled"].is_monotonic_increasing
    assert table.loc[1024, "n_upscaled"] == 3                          # 2 x (819 wide, retina side 737) and 640x480
    assert table.loc[1024, "max_upscale"] == pytest.approx(1024 / 640)


def test_coverage_by_resolution_orders_by_size_and_factor():
    table = sp.coverage_by_resolution(meta_frame(), (256, 1024), top_k=3)
    assert table.index[0] == "1050x1050" and table.loc["1050x1050", "n"] == 2
    assert table.loc["1050x1050", 1024] < 1.0 < table.loc["819x614", 1024]


def test_memory_estimates_formulae():
    m = sp.memory_estimates(1000, 512, batch_size=8)
    assert m["ram_all_gb"] == pytest.approx(1000 * 512 * 512 * 3 / 1e9)
    assert m["batch_gb"] == pytest.approx(8 * 512 * 512 * 3 * 4 / 1e9)
    assert m["relative_compute"] == pytest.approx(4.0)
    assert sp.memory_estimates(1, 256)["relative_compute"] == 1.0


def test_select_sample_covers_resolutions_and_is_deterministic():
    meta = meta_frame()
    a, b = sp.select_sample(meta, n=4, seed=1), sp.select_sample(meta, n=4, seed=1)
    pd.testing.assert_frame_equal(a, b)
    assert len(a) == 4
    assert len(sp.select_sample(meta, n=100)) == 6
    full = sp.select_sample(meta, n=4, seed=0)
    assert full[["width", "height"]].drop_duplicates().shape[0] == 4   # 4 resolutions, 4 slots


def test_profile_and_plan_table(tmp_path):
    manifest, root = make_dataset(tmp_path)
    paths = sorted(root.glob("*_images/*.png"))
    profile = sp.profile_sizes(paths, (32, 64))
    assert len(profile) == len(paths) * 2
    assert set(profile.columns) == {"path", "size", "decode_decide_s", "process_s", "png_bytes"}
    meta = meta_frame()
    plan = sp.plan_table(meta, profile, (32, 64), n_jobs=2)
    assert list(plan["size"]) == [32, 64]
    assert plan.loc[1, "relative_compute"] == pytest.approx(4 * plan.loc[0, "relative_compute"])
    assert plan.loc[1, "ram_all_gb"] == pytest.approx(4 * plan.loc[0, "ram_all_gb"])
    assert plan["build_min_parallel"].iloc[0] == pytest.approx(plan["build_min_serial"].iloc[0] / 2)
    assert (plan["disk_gb"] > 0).all()
    with pytest.raises(ValueError):
        sp.plan_table(meta, profile, (32, 999))
