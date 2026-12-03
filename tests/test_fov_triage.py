import matplotlib

matplotlib.use("Agg")

import pandas as pd
import pytest

from fundus.features.fov_triage import (
    CATEGORY_DESCRIPTIONS,
    display_fov_triage_batch,
    display_fov_triage_progress,
    format_category_guide,
    initialize_fov_triage,
    next_fov_triage_batch,
    save_fov_triage_batch,
)


def _write_metadata(path, rows):
    pd.DataFrame(rows).to_csv(path, index=False)


def _rows(count, **extra):
    return [
        {
            "image_id": f"img-{index}",
            "image_path": f"/img-{index}.png",
            "fov_saturated": True,
            **extra,
        }
        for index in range(count)
    ]


def test_initialize_preserves_decisions_and_adds_new_flagged_ids(tmp_path):
    metadata_csv = tmp_path / "metadata.csv"
    triage_csv = tmp_path / "qa" / "triage.csv"

    _write_metadata(
        metadata_csv,
        [
            {"image_id": "img-1", "image_path": "/img-1.png", "fov_saturated": True},
            {"image_id": "img-2", "image_path": "/img-2.png", "fov_saturated": False},
            {"image_id": "img-3", "image_path": "/img-3.png", "fov_saturated": True},
        ],
    )

    initial = initialize_fov_triage(metadata_csv, triage_csv)
    assert initial["image_id"].tolist() == ["img-1", "img-3"]
    assert initial["fov_triage"].tolist() == ["pending", "pending"]

    save_fov_triage_batch(
        triage_csv,
        pd.DataFrame(
            [{"image_id": "img-1", "fov_triage": "A", "reason": "Visible retinal field"}]
        ),
    )

    _write_metadata(
        metadata_csv,
        [
            {"image_id": "img-1", "image_path": "/img-1.png", "fov_saturated": True},
            {"image_id": "img-2", "image_path": "/img-2.png", "fov_saturated": False},
            {"image_id": "img-3", "image_path": "/img-3.png", "fov_saturated": True},
            {"image_id": "img-4", "image_path": "/img-4.png", "fov_saturated": True},
        ],
    )

    updated = initialize_fov_triage(metadata_csv, triage_csv)
    statuses = updated.set_index("image_id")["fov_triage"].to_dict()

    assert statuses == {"img-1": "A", "img-3": "pending", "img-4": "pending"}


def test_initialize_parses_string_boolean_flags(tmp_path):
    metadata_csv = tmp_path / "metadata.csv"
    triage_csv = tmp_path / "triage.csv"
    metadata_csv.write_text(
        "image_id,image_path,fov_saturated\n"
        "a,/a.png,False\n"
        "b,/b.png,True\n"
        "c,/c.png,0\n"
        "d,/d.png,1\n"
    )

    review = initialize_fov_triage(metadata_csv, triage_csv)
    assert review["image_id"].tolist() == ["b", "d"]


def test_initialize_rejects_bad_metadata(tmp_path):
    triage_csv = tmp_path / "triage.csv"

    missing_col = tmp_path / "m1.csv"
    missing_col.write_text("image_id,image_path\na,/a.png\n")
    with pytest.raises(ValueError, match="missing required columns"):
        initialize_fov_triage(missing_col, triage_csv)

    duplicate = tmp_path / "m2.csv"
    duplicate.write_text(
        "image_id,image_path,fov_saturated\na,/a.png,True\na,/b.png,True\n"
    )
    with pytest.raises(ValueError, match="duplicate image_id"):
        initialize_fov_triage(duplicate, triage_csv)

    bad_flag = tmp_path / "m3.csv"
    bad_flag.write_text("image_id,image_path,fov_saturated\na,/a.png,maybe\n")
    with pytest.raises(ValueError, match="Invalid fov_saturated"):
        initialize_fov_triage(bad_flag, triage_csv)

    with pytest.raises(FileNotFoundError):
        initialize_fov_triage(tmp_path / "nope.csv", triage_csv)


def test_initialize_raises_when_review_contains_unflagged_ids(tmp_path):
    metadata_csv = tmp_path / "metadata.csv"
    triage_csv = tmp_path / "triage.csv"

    _write_metadata(metadata_csv, _rows(2))
    initialize_fov_triage(metadata_csv, triage_csv)

    _write_metadata(metadata_csv, _rows(1))
    with pytest.raises(ValueError, match="no longer flagged"):
        initialize_fov_triage(metadata_csv, triage_csv)


def test_next_batch_returns_five_pending_images_and_resumes(tmp_path):
    metadata_csv = tmp_path / "metadata.csv"
    triage_csv = tmp_path / "triage.csv"

    _write_metadata(
        metadata_csv,
        [{**row, "diagnosis": index % 5} for index, row in enumerate(_rows(7))],
    )

    first_batch = next_fov_triage_batch(metadata_csv, triage_csv, batch_size=5)

    assert first_batch["image_id"].tolist() == [f"img-{i}" for i in range(5)]
    assert "diagnosis" not in first_batch.columns

    save_fov_triage_batch(
        triage_csv,
        pd.DataFrame(
            [
                {"image_id": image_id, "fov_triage": "B", "reason": ""}
                for image_id in first_batch["image_id"]
            ]
        ),
    )

    second_batch = next_fov_triage_batch(metadata_csv, triage_csv, batch_size=5)
    assert second_batch["image_id"].tolist() == ["img-5", "img-6"]

    save_fov_triage_batch(
        triage_csv,
        pd.DataFrame(
            [
                {"image_id": image_id, "fov_triage": "A"}
                for image_id in second_batch["image_id"]
            ]
        ),
    )

    done = next_fov_triage_batch(metadata_csv, triage_csv, batch_size=5)
    assert done.empty
    assert list(done.columns) == ["image_id", "image_path", "fov_triage", "reason"]


def test_next_batch_rejects_invalid_batch_size(tmp_path):
    metadata_csv = tmp_path / "metadata.csv"
    _write_metadata(metadata_csv, _rows(1))
    with pytest.raises(ValueError, match="batch_size"):
        next_fov_triage_batch(metadata_csv, tmp_path / "t.csv", batch_size=0)


def test_progress_updates_after_saving_reviews_and_confirms_completion(tmp_path):
    metadata_csv = tmp_path / "metadata.csv"
    triage_csv = tmp_path / "triage.csv"
    _write_metadata(metadata_csv, _rows(5))

    initial = display_fov_triage_progress(metadata_csv, triage_csv, show=False)
    assert initial["total"] == 5
    assert initial["reviewed"] == 0
    assert initial["remaining"] == 5
    assert initial["percent"] == 0

    save_fov_triage_batch(
        triage_csv,
        pd.DataFrame(
            [
                {"image_id": "img-0", "fov_triage": "A"},
                {"image_id": "img-1", "fov_triage": "B"},
            ]
        ),
    )
    partial = display_fov_triage_progress(metadata_csv, triage_csv, show=False)
    assert partial["reviewed"] == 2
    assert partial["remaining"] == 3
    assert partial["percent"] == 40
    assert partial["message"] == "2 reviewed; 3 images remaining."

    save_fov_triage_batch(
        triage_csv,
        pd.DataFrame(
            [
                {"image_id": f"img-{index}", "fov_triage": "A"}
                for index in range(2, 5)
            ]
        ),
    )
    complete = display_fov_triage_progress(metadata_csv, triage_csv, show=False)
    assert complete["reviewed"] == 5
    assert complete["remaining"] == 0
    assert complete["percent"] == 100
    assert complete["message"] == "All 5 saturated images have been reviewed."


def test_progress_confirms_when_no_images_were_flagged(tmp_path):
    metadata_csv = tmp_path / "metadata.csv"
    triage_csv = tmp_path / "triage.csv"
    _write_metadata(
        metadata_csv,
        [{"image_id": "img-0", "image_path": "/img-0.png", "fov_saturated": False}],
    )

    progress = display_fov_triage_progress(metadata_csv, triage_csv, show=False)

    assert progress["total"] == 0
    assert progress["reviewed"] == 0
    assert progress["remaining"] == 0
    assert progress["message"] == "No saturated images were flagged; nothing to review."


def test_next_batch_excludes_label_columns_but_keeps_geometry(tmp_path):
    metadata_csv = tmp_path / "metadata.csv"
    _write_metadata(
        metadata_csv,
        [
            {
                **row,
                "width": 100,
                "height": 80,
                "fov_area_fraction": 0.99,
                "diagnosis": 3,
                "split": "train",
            }
            for row in _rows(2)
        ],
    )

    batch = next_fov_triage_batch(metadata_csv, tmp_path / "t.csv")
    assert list(batch.columns) == [
        "image_id",
        "image_path",
        "width",
        "height",
        "fov_area_fraction",
        "fov_triage",
        "reason",
    ]


def test_save_records_utc_timestamp_and_allows_corrections(tmp_path):
    metadata_csv = tmp_path / "metadata.csv"
    triage_csv = tmp_path / "triage.csv"
    _write_metadata(metadata_csv, _rows(2))
    initialize_fov_triage(metadata_csv, triage_csv)

    saved = save_fov_triage_batch(
        triage_csv,
        pd.DataFrame([{"image_id": "img-0", "fov_triage": "a", "reason": " ok "}]),
    )
    row = saved.set_index("image_id").loc["img-0"]
    assert row["fov_triage"] == "A"
    assert row["reason"] == "ok"
    stamp = pd.Timestamp(row["reviewed_at"])
    assert stamp.tzinfo is not None and stamp.utcoffset().total_seconds() == 0
    assert saved.set_index("image_id").loc["img-1", "reviewed_at"] == ""

    corrected = save_fov_triage_batch(
        triage_csv,
        pd.DataFrame([{"image_id": "img-0", "fov_triage": "C", "reason": "blurry"}]),
    )
    assert corrected.set_index("image_id").loc["img-0", "fov_triage"] == "C"
    reread = pd.read_csv(triage_csv, keep_default_na=False).set_index("image_id")
    assert reread.loc["img-0", "reason"] == "blurry"
    assert not (tmp_path / "triage.csv.tmp").exists()


def test_save_assigns_decisions_to_displayed_batch_in_order(tmp_path):
    metadata_csv = tmp_path / "metadata.csv"
    triage_csv = tmp_path / "triage.csv"
    _write_metadata(metadata_csv, _rows(3))

    batch = next_fov_triage_batch(metadata_csv, triage_csv, batch_size=3)
    decisions = pd.DataFrame(
        [
            {"fov_triage": "A", "reason": "Visible retina"},
            {"fov_triage": "B", "reason": "Tightly framed"},
            {"fov_triage": "C", "reason": "Severe blur"},
        ]
    )

    review = save_fov_triage_batch(triage_csv, decisions, batch=batch)

    actual = review.set_index("image_id")["fov_triage"].to_dict()
    assert actual == {"img-0": "A", "img-1": "B", "img-2": "C"}


def test_save_requires_matching_batch_when_updates_omit_image_ids(tmp_path):
    metadata_csv = tmp_path / "metadata.csv"
    triage_csv = tmp_path / "triage.csv"
    _write_metadata(metadata_csv, _rows(2))
    initialize_fov_triage(metadata_csv, triage_csv)

    decisions = pd.DataFrame([{"fov_triage": "A", "reason": ""}])
    with pytest.raises(ValueError, match="Pass the displayed batch"):
        save_fov_triage_batch(triage_csv, decisions)

    batch = next_fov_triage_batch(metadata_csv, triage_csv, batch_size=2)
    with pytest.raises(ValueError, match="number of updates must match"):
        save_fov_triage_batch(triage_csv, decisions, batch=batch)


def test_save_requires_reason_for_category_c(tmp_path):
    metadata_csv = tmp_path / "metadata.csv"
    triage_csv = tmp_path / "triage.csv"
    _write_metadata(metadata_csv, _rows(1))
    initialize_fov_triage(metadata_csv, triage_csv)

    for update in (
        {"image_id": "img-0", "fov_triage": "C"},
        {"image_id": "img-0", "fov_triage": "C", "reason": "   "},
    ):
        with pytest.raises(ValueError, match="requires a reason"):
            save_fov_triage_batch(triage_csv, pd.DataFrame([update]))

    # Nothing was written by the failed saves.
    assert pd.read_csv(triage_csv)["fov_triage"].tolist() == ["pending"]


def test_save_rejects_unknown_ids_and_invalid_categories(tmp_path):
    metadata_csv = tmp_path / "metadata.csv"
    triage_csv = tmp_path / "triage.csv"

    _write_metadata(metadata_csv, _rows(1))
    initialize_fov_triage(metadata_csv, triage_csv)

    with pytest.raises(ValueError, match="not in the review CSV"):
        save_fov_triage_batch(
            triage_csv,
            pd.DataFrame([{"image_id": "unknown", "fov_triage": "A"}]),
        )

    with pytest.raises(ValueError, match="A, B, or C"):
        save_fov_triage_batch(
            triage_csv,
            pd.DataFrame([{"image_id": "img-0", "fov_triage": "D"}]),
        )

    with pytest.raises(ValueError, match="A, B, or C"):
        save_fov_triage_batch(
            triage_csv,
            pd.DataFrame([{"image_id": "img-0", "fov_triage": "pending"}]),
        )


def test_save_rejects_malformed_updates(tmp_path):
    metadata_csv = tmp_path / "metadata.csv"
    triage_csv = tmp_path / "triage.csv"
    _write_metadata(metadata_csv, _rows(2))

    with pytest.raises(FileNotFoundError):
        save_fov_triage_batch(
            triage_csv, pd.DataFrame([{"image_id": "img-0", "fov_triage": "A"}])
        )

    initialize_fov_triage(metadata_csv, triage_csv)

    with pytest.raises(ValueError, match="must contain a fov_triage column"):
        save_fov_triage_batch(triage_csv, pd.DataFrame([{"image_id": "img-0"}]))

    with pytest.raises(ValueError, match="Unexpected update columns"):
        save_fov_triage_batch(
            triage_csv,
            pd.DataFrame(
                [{"image_id": "img-0", "fov_triage": "A", "diagnosis": 1}]
            ),
        )

    with pytest.raises(ValueError, match="empty review batch"):
        save_fov_triage_batch(
            triage_csv, pd.DataFrame(columns=["image_id", "fov_triage"])
        )

    with pytest.raises(ValueError, match="duplicate image_id"):
        save_fov_triage_batch(
            triage_csv,
            pd.DataFrame(
                [
                    {"image_id": "img-0", "fov_triage": "A"},
                    {"image_id": "img-0", "fov_triage": "B"},
                ]
            ),
        )


def test_review_csv_with_lowercase_status_is_normalized(tmp_path):
    metadata_csv = tmp_path / "metadata.csv"
    triage_csv = tmp_path / "triage.csv"
    _write_metadata(metadata_csv, _rows(2))
    initialize_fov_triage(metadata_csv, triage_csv)

    frame = pd.read_csv(triage_csv)
    frame.loc[0, "fov_triage"] = "b"
    frame.loc[1, "fov_triage"] = "Pending"
    frame.to_csv(triage_csv, index=False)

    review = initialize_fov_triage(metadata_csv, triage_csv)
    assert review["fov_triage"].tolist() == ["B", "pending"]


def test_duplicate_group_is_reviewed_once_and_decision_is_shared(tmp_path):
    metadata_csv = tmp_path / "metadata.csv"
    triage_csv = tmp_path / "triage.csv"
    duplicate_groups_csv = tmp_path / "duplicate_groups.csv"

    _write_metadata(
        metadata_csv,
        [
            {"image_id": "copy-a", "image_path": "/copy-a.png", "fov_saturated": True},
            {"image_id": "copy-b", "image_path": "/copy-b.png", "fov_saturated": True},
            {"image_id": "other", "image_path": "/other.png", "fov_saturated": True},
        ],
    )
    pd.DataFrame(
        [
            {"image_id": "copy-a", "group_id": 10},
            {"image_id": "copy-b", "group_id": 10},
            {"image_id": "other", "group_id": 11},
        ]
    ).to_csv(duplicate_groups_csv, index=False)

    batch = next_fov_triage_batch(
        metadata_csv,
        triage_csv,
        batch_size=5,
        duplicate_groups_csv=duplicate_groups_csv,
    )
    assert batch["image_id"].tolist() == ["copy-a", "other"]

    save_fov_triage_batch(
        triage_csv,
        pd.DataFrame([{"image_id": "copy-a", "fov_triage": "B", "reason": "Usable"}]),
        duplicate_groups_csv=duplicate_groups_csv,
    )

    review = pd.read_csv(triage_csv).set_index("image_id")
    assert review.loc["copy-a", "fov_triage"] == "B"
    assert review.loc["copy-b", "fov_triage"] == "B"
    assert review.loc["copy-b", "reviewed_at"] == review.loc["copy-a", "reviewed_at"]
    assert review.loc["other", "fov_triage"] == "pending"

    remaining = next_fov_triage_batch(
        metadata_csv,
        triage_csv,
        batch_size=5,
        duplicate_groups_csv=duplicate_groups_csv,
    )
    assert remaining["image_id"].tolist() == ["other"]


def test_duplicate_group_conflicts_and_missing_groups_are_rejected(tmp_path):
    metadata_csv = tmp_path / "metadata.csv"
    triage_csv = tmp_path / "triage.csv"
    groups_csv = tmp_path / "groups.csv"
    _write_metadata(metadata_csv, _rows(2))
    initialize_fov_triage(metadata_csv, triage_csv)

    pd.DataFrame(
        [
            {"image_id": "img-0", "group_id": 1},
            {"image_id": "img-1", "group_id": 1},
        ]
    ).to_csv(groups_csv, index=False)

    with pytest.raises(ValueError, match="conflicting categories"):
        save_fov_triage_batch(
            triage_csv,
            pd.DataFrame(
                [
                    {"image_id": "img-0", "fov_triage": "A"},
                    {"image_id": "img-1", "fov_triage": "B"},
                ]
            ),
            duplicate_groups_csv=groups_csv,
        )

    pd.DataFrame([{"image_id": "img-0", "group_id": 1}]).to_csv(
        groups_csv, index=False
    )
    with pytest.raises(ValueError, match="does not cover"):
        next_fov_triage_batch(
            metadata_csv, triage_csv, duplicate_groups_csv=groups_csv
        )


def _make_batch(tmp_path, count=1):
    from PIL import Image

    rows = []
    for index in range(count):
        image_path = tmp_path / f"img-{index}.png"
        Image.new("RGB", (40, 30), color=(100, 50, 20)).save(image_path)
        rows.append(
            {
                "image_id": f"img-{index}",
                "image_path": str(image_path),
                "width": 40,
                "height": 30,
                "diagnosis": 4,
            }
        )
    return pd.DataFrame(rows)


def test_display_batch_loads_images_and_labels_them_by_id(tmp_path):
    import matplotlib.pyplot as plt

    figure = display_fov_triage_batch(_make_batch(tmp_path), columns=2, show=False)
    try:
        assert figure.axes[0].images
        assert figure.axes[0].get_title() == "img-0\n40 x 30"
        assert "diagnosis" not in figure.axes[0].get_title()
    finally:
        plt.close(figure)


def test_display_description_flag_controls_category_legend(tmp_path):
    import matplotlib.pyplot as plt

    batch = _make_batch(tmp_path)

    without = display_fov_triage_batch(batch, show=False)
    with_guide = display_fov_triage_batch(batch, description=True, show=False)
    try:
        assert not without.texts
        legend = " ".join(text.get_text() for text in with_guide.texts)
        for key, text in CATEGORY_DESCRIPTIONS.items():
            assert f"{key}: {text}" in legend
    finally:
        plt.close(without)
        plt.close(with_guide)


def test_display_handles_empty_batch_and_bad_inputs(tmp_path):
    import matplotlib.pyplot as plt

    empty = pd.DataFrame(columns=["image_id", "image_path"])
    figure = display_fov_triage_batch(empty, show=False)
    try:
        assert figure.axes[0].texts[0].get_text() == "No pending images to review"
    finally:
        plt.close(figure)

    with pytest.raises(ValueError, match="columns must be"):
        display_fov_triage_batch(empty, columns=0, show=False)

    with pytest.raises(ValueError, match="missing required columns"):
        display_fov_triage_batch(pd.DataFrame([{"image_id": "x"}]), show=False)

    with pytest.raises(FileNotFoundError):
        display_fov_triage_batch(
            pd.DataFrame([{"image_id": "x", "image_path": str(tmp_path / "no.png")}]),
            show=False,
        )

    with pytest.raises(ValueError, match="Image path is empty"):
        display_fov_triage_batch(
            pd.DataFrame([{"image_id": "x", "image_path": ""}]), show=False
        )


def test_format_category_guide_lists_all_categories():
    guide = format_category_guide()
    for key in ("A", "B", "C"):
        assert f"{key}:" in guide
