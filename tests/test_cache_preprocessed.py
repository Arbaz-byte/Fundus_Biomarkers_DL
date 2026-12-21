"""Tests for scripts/cache_preprocessed.py (run through ``main(argv)``)."""
import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

from synthetic import make_dataset

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "cache_preprocessed.py"
spec = importlib.util.spec_from_file_location("cache_preprocessed", SCRIPT)
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


@pytest.fixture
def project(tmp_path):
    manifest, root = make_dataset(tmp_path / "src")
    manifest.to_csv(tmp_path / "split.csv", index=False)
    ids = manifest[manifest["split"] != "test"]["id_code"]
    pd.DataFrame({"image_id": ids, "group_id": [f"g{i}" for i in range(len(ids))]}).to_csv(tmp_path / "groups.csv", index=False)
    return tmp_path


def run(project, *extra):
    return script.main(["--size", "32", "--manifest", str(project / "split.csv"), "--source-root", str(project / "src"),
                        "--groups", str(project / "groups.csv"), "--frozen-root", str(project / "frozen"), *extra])


def test_default_build_writes_one_folder(project):
    records = run(project)
    folder = project / "frozen" / "aptos_32px_rule"
    assert (folder / "manifest.csv").exists() and (folder / "config.json").exists()
    assert {p.name for p in folder.iterdir() if p.is_dir()} == {"train", "val"}
    assert len(records) == 4 and "group_id" in records.columns and records["group_id"].notna().all()


def test_size_switch_makes_separate_folders(project):
    run(project)
    script.main(["--size", "48", "--manifest", str(project / "split.csv"), "--source-root", str(project / "src"),
                 "--frozen-root", str(project / "frozen")])
    assert {p.name for p in (project / "frozen").iterdir()} == {"aptos_32px_rule", "aptos_48px_rule"}


def test_dry_run_and_limit(project):
    run(project, "--dry-run")
    assert (project / "frozen" / "aptos_32px_rule_dryrun" / "config.json").exists()
    assert not (project / "frozen" / "aptos_32px_rule").exists()


def test_test_split_needs_flag(project):
    with pytest.raises(ValueError, match="sealed"):
        run(project, "--splits", "train", "test")
    run(project, "--splits", "test", "--allow-test")
    config = json.loads((project / "frozen" / "aptos_32px_rule" / "config.json").read_text())
    assert config["includes_test"] is True


def test_missing_source_exits(project):
    with pytest.raises(SystemExit):
        script.main(["--manifest", str(project / "split.csv"), "--source-root", str(project / "nowhere")])


def test_load_manifest_without_groups_file(project):
    manifest = script.load_manifest(project / "split.csv", project / "absent.csv")
    assert "group_id" not in manifest.columns
