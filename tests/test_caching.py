"""Tests for fundus.caching: layout, sealed test split, rule thresholds, config guard."""
import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from fundus import caching
from fundus.features.fov_threshold import decide_mask
from fundus.preprocessing import preprocess_basic
from synthetic import make_dataset, make_fundus


@pytest.fixture
def dataset(tmp_path):
    manifest, root = make_dataset(tmp_path / "src")
    return manifest, caching.index_raw_images(root, "*_images/*.png"), tmp_path


def test_index_flat_and_nested_layouts(tmp_path):
    _, flat = make_dataset(tmp_path / "flat", layout="flat")
    _, nested = make_dataset(tmp_path / "nested", layout="nested")
    assert len(caching.index_raw_images(flat, "*_images/*.png")) == 5
    assert len(caching.index_raw_images(nested)) == 5          # default pattern is the nested one
    assert caching.index_raw_images(flat) == {}                # wrong pattern finds nothing


def test_index_duplicate_stem_raises(tmp_path):
    for folder in ("a", "b"):
        (tmp_path / folder).mkdir()
        Image.fromarray(make_fundus(40, 40)).save(tmp_path / folder / "same.png")
    with pytest.raises(ValueError):
        caching.index_raw_images(tmp_path, "*/*.png")


def test_frozen_dir_name():
    assert caching.frozen_dir_name(512) == "aptos_512px_rule"
    assert caching.frozen_dir_name(256, "fixed") == "aptos_256px_t10"
    assert caching.frozen_dir_name(512, limit=10) == "aptos_512px_rule_dryrun"


def test_cache_images_layout_columns_and_default_splits(dataset):
    manifest, index, tmp = dataset
    out = tmp / "cache"
    records = caching.cache_images(manifest, index, out, size=64)
    assert set(records["split"]) == {"train", "val"}                     # test is not touched
    assert not (out / "test").exists()
    for row in records.itertuples():
        path = out / row.rel_path
        assert path.exists() and row.rel_path == f"{row.split}/{row.image_id}.png"
        assert Image.open(path).size == (64, 64)
    for column in ("image_id", "split", "diagnosis", "resolution", "native_width", "mask_threshold", "mask_status",
                   "area_base", "area_rule", "padding_fraction", "source_side_px", "upscaled", "size_px",
                   "fov_area_fraction", "seconds"):
        assert column in records.columns
    assert list(zip(records["split"], records["image_id"])) == sorted(zip(records["split"], records["image_id"]))


def test_sealed_test_split(dataset):
    manifest, index, tmp = dataset
    with pytest.raises(ValueError, match="sealed"):
        caching.cache_images(manifest, index, tmp / "c", size=32, splits=("train", "test"))
    records = caching.cache_images(manifest, index, tmp / "c", size=32, splits=("test",), allow_test=True)
    assert len(records) == 1 and (tmp / "c" / "test" / "aaa000000004.png").exists()


def test_cache_matches_preprocess_with_chosen_threshold(dataset):
    manifest, index, tmp = dataset
    records = caching.cache_images(manifest, index, tmp / "c", size=64).set_index("image_id")
    for image_id in records.index:
        rgb = np.asarray(Image.open(index[image_id]).convert("RGB"))
        threshold = records.loc[image_id, "mask_threshold"]
        assert threshold == decide_mask(rgb)["threshold"]
        expected = preprocess_basic(rgb, size=64, black_threshold=int(threshold))
        cached = np.asarray(Image.open(tmp / "c" / records.loc[image_id, "rel_path"]))
        assert np.array_equal(cached, expected)
    assert records.loc["aaa000000002", "mask_threshold"] >= 17       # corner ~14 raises the threshold
    assert records.loc["aaa000000001", "mask_threshold"] == 10


def test_fixed_rule_uses_given_threshold(dataset):
    manifest, index, tmp = dataset
    records = caching.cache_images(manifest, index, tmp / "c", size=32, mask_rule="fixed", black_threshold=12)
    assert set(records["mask_threshold"]) == {12}
    with pytest.raises(ValueError):
        caching.cache_images(manifest, index, tmp / "c", size=32, mask_rule="bogus")


def test_limit_overwrite_and_missing_source(dataset):
    manifest, index, tmp = dataset
    assert len(caching.cache_images(manifest, index, tmp / "c", size=32, limit=2)) == 2
    path = tmp / "c" / "train" / "aaa000000001.png"
    path.write_bytes(b"x")
    caching.cache_images(manifest, index, tmp / "c", size=32)                 # keeps existing file
    assert path.read_bytes() == b"x"
    caching.cache_images(manifest, index, tmp / "c", size=32, overwrite=True)
    assert Image.open(path).size == (32, 32)
    with pytest.raises(FileNotFoundError):
        caching.cache_images(manifest, {}, tmp / "d", size=32)


def test_parallel_equals_serial(dataset):
    manifest, index, tmp = dataset
    a = caching.cache_images(manifest, index, tmp / "a", size=32, n_jobs=1).drop(columns="seconds")
    b = caching.cache_images(manifest, index, tmp / "b", size=32, n_jobs=2).drop(columns="seconds")
    pd.testing.assert_frame_equal(a, b)


def test_write_frozen_cache_config_resume_and_guard(dataset):
    manifest, index, tmp = dataset
    cache_dir, records = caching.write_frozen_cache(manifest, index, tmp / "frozen", size=32, source_root="src")
    assert cache_dir.name == "aptos_32px_rule"
    config = json.loads((cache_dir / "config.json").read_text())
    assert config["frozen"] and not config["includes_test"] and config["n_images"] == 4
    assert config["counts_by_split"] == {"train": 3, "val": 1}
    assert config["rule_params"]["floor"] == 10
    config2, manifest2 = caching.load_frozen_cache(cache_dir)
    assert len(manifest2) == 4 and config2["size_px"] == 32
    caching.write_frozen_cache(manifest, index, tmp / "frozen", size=32)           # same settings: resume
    config["black_threshold"] = 99                      # pretend it was built with other settings
    (cache_dir / "config.json").write_text(json.dumps(config))
    with pytest.raises(FileExistsError):
        caching.write_frozen_cache(manifest, index, tmp / "frozen", size=32)
    caching.write_frozen_cache(manifest, index, tmp / "frozen", size=32, overwrite=True)   # explicit override works


def test_dry_run_goes_to_separate_folder_and_is_not_frozen(dataset):
    manifest, index, tmp = dataset
    cache_dir, _ = caching.write_frozen_cache(manifest, index, tmp / "frozen", size=32, limit=2)
    assert cache_dir.name.endswith("_dryrun")
    assert json.loads((cache_dir / "config.json").read_text())["frozen"] is False


def test_load_frozen_cache_detects_missing_image(dataset):
    manifest, index, tmp = dataset
    cache_dir, _ = caching.write_frozen_cache(manifest, index, tmp / "frozen", size=32)
    (cache_dir / "val" / "aaa000000003.png").unlink()
    with pytest.raises(FileNotFoundError):
        caching.load_frozen_cache(cache_dir)
