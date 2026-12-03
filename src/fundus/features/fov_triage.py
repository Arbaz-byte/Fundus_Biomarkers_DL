"""Human-in-the-loop triage of saturated field-of-view (FOV) fundus images.

What this module does
---------------------
The metadata builder sets ``fov_saturated = True`` when its automatic
field-of-view mask (black-border threshold = 10) covers nearly the whole
image. For APTOS this flagged 164 of 3111 images. The flag only describes a
possible *mask-detection limitation*; it does not mean the image is unusable.

This module lets a human reviewer look at those flagged images in small
batches, assign each one a category, and store the decision (with a UTC
timestamp) in a separate review CSV. Every call to
:func:`next_fov_triage_batch` resumes where the previous review stopped.

Categories
----------
* ``A``: the detector missed a retinal boundary, but the image is usable.
* ``B``: the retina fills or touches the frame, but the image is usable.
* ``C``: the image is genuinely unusable for the task. A reason is required.

Use ``display_fov_triage_batch(batch, description=True)`` to print this
legend on the review figure while reviewing.

Inputs
------
* ``metadata_csv`` (required): one row per image with at least ``image_id``,
  ``image_path`` and ``fov_saturated``. Optional ``width``, ``height`` and
  ``fov_area_fraction`` are shown to the reviewer. Any other column (for
  example ``diagnosis`` or ``split``) is never returned in a review batch.
* ``triage_csv`` (required): path of the review CSV. It is created on first
  use and updated afterwards.
* ``duplicate_groups_csv`` (optional): ``image_id`` and ``group_id`` columns.
  Duplicate images are reviewed once and the decision is shared by the group.

Output
------
The review CSV (``triage_csv``) with exactly these columns, one row per
saturated image:

* ``image_id``
* ``fov_triage``: ``pending``, ``A``, ``B`` or ``C``
* ``reason``: free text (mandatory for ``C``)
* ``reviewed_at``: UTC ISO timestamp of the decision (empty while pending)

The review CSV is quality-control metadata, not a model feature table, and
should not be passed to the model as input.

Flow
----
1. :func:`next_fov_triage_batch` reads the metadata, creates or refreshes the
   review CSV (all rows ``pending`` on first run, old decisions kept) and
   returns the next ``batch_size`` pending images (diagnosis-blind).
2. :func:`display_fov_triage_batch` shows those images, optionally with the
   A/B/C legend (``description=True``).
3. The reviewer builds a DataFrame with ``image_id``, ``fov_triage`` and
   ``reason`` and passes it to :func:`save_fov_triage_batch`, which validates
   it, stamps ``reviewed_at`` and writes the CSV atomically.
4. Call :func:`display_fov_triage_progress` after each save to refresh the
   reviewed/total progress bar.
5. Calling :func:`next_fov_triage_batch` again returns the next pending batch.
   Repeat until it returns an empty DataFrame; the progress display confirms
   when all flagged images have been reviewed."""


from datetime import datetime, timezone
from math import ceil
from pathlib import Path
from typing import TYPE_CHECKING, Dict, Optional, Union

import pandas as pd

if TYPE_CHECKING:
    from matplotlib.figure import Figure

PathLike = Union[str, Path]

REVIEW_COLUMNS = ["image_id", "fov_triage", "reason", "reviewed_at"]
VALID_STATUSES = {"pending", "A", "B", "C"}
VALID_DECISIONS = {"A", "B", "C"}
CATEGORY_DESCRIPTIONS = {
    "A": "The detector missed a retinal boundary, but the image is usable.",
    "B": "The retina fills or touches the frame, but the image is still usable.",
    "C": "The image is unusable for the task, such as from severe blur, "
    "obstruction, or too little visible retina. A reason is required.",
}


def format_category_guide() -> str:
    """Return the A/B/C category legend as printable text.

    Returns:
        A multi-line string with one line per category, for example
        ``"A: The detector missed a retinal boundary, ..."``.
    """
    lines = ["FOV triage categories:"]
    lines.extend(f"  {key}: {text}" for key, text in CATEGORY_DESCRIPTIONS.items())
    return "\n".join(lines)


def _read_metadata(metadata_csv: PathLike) -> pd.DataFrame:
    """Read metadata and validate the columns needed to build a review queue.

    The ``fov_saturated`` CSV values are parsed explicitly so strings such as
    ``"False"`` are treated as false rather than as truthy non-empty strings.
    ``image_id`` values are stripped of surrounding whitespace so they match
    the IDs stored in the review CSV. Other columns are kept internally but
    are only exposed by :func:`next_fov_triage_batch` if explicitly selected.

    Args:
        metadata_csv: CSV produced by the image metadata workflow. It must
            contain ``image_id``, ``image_path``, and ``fov_saturated``.

    Returns:
        A copy of the metadata with ``image_id`` as a pandas string column
        and ``fov_saturated`` as booleans.

    Raises:
        ValueError: If required columns are absent, IDs are empty or repeated,
            or a saturation value cannot be parsed as a boolean.
        FileNotFoundError: If ``metadata_csv`` does not exist.
    """
    metadata = pd.read_csv(metadata_csv, dtype={"image_id": "string"})
    required = {"image_id", "image_path", "fov_saturated"}
    missing = required - set(metadata.columns)

    if missing:
        raise ValueError(f"Metadata is missing required columns: {sorted(missing)}")

    metadata = metadata.copy()
    if metadata["image_id"].isna().any():
        raise ValueError("Metadata contains an empty image_id")
    metadata["image_id"] = metadata["image_id"].str.strip()

    if metadata["image_id"].eq("").any():
        raise ValueError("Metadata contains an empty image_id")

    if metadata["image_id"].duplicated().any():
        raise ValueError("Metadata contains duplicate image_id values")

    # Parse CSV booleans explicitly; never rely on bool("False"), which is True.
    raw_flags = metadata["fov_saturated"].astype("string").str.strip().str.lower()
    flag_values = raw_flags.map(
        {
            "true": True,
            "false": False,
            "1": True,
            "0": False,
            "1.0": True,
            "0.0": False,
        }
    )

    if flag_values.isna().any():
        bad_values = sorted(raw_flags[flag_values.isna()].dropna().unique().tolist())
        raise ValueError(f"Invalid fov_saturated values: {bad_values}")

    metadata["fov_saturated"] = flag_values.astype(bool)
    return metadata


def _validate_review(review: pd.DataFrame, source: PathLike) -> pd.DataFrame:
    """Validate and normalize the review table schema and annotation values.

    Statuses are normalized so hand-edited files still load: ``a`` becomes
    ``A`` and ``Pending`` becomes ``pending``.

    Args:
        review: Review rows loaded from a CSV or prepared for saving.
        source: Path used in validation error messages.

    Returns:
        A copy with columns in :data:`REVIEW_COLUMNS` order and normalized
        string values.

    Raises:
        ValueError: If the columns are incorrect, IDs are empty or repeated,
            or a status is not ``pending``, ``A``, ``B``, or ``C``.
    """
    if set(review.columns) != set(REVIEW_COLUMNS):
        raise ValueError(
            f"{source} must contain exactly these columns: {REVIEW_COLUMNS}"
        )

    review = review.loc[:, REVIEW_COLUMNS].copy()
    review["image_id"] = review["image_id"].astype("string").str.strip()

    if review["image_id"].isna().any() or review["image_id"].eq("").any():
        raise ValueError(f"{source} contains an empty image_id value.")

    if review["image_id"].duplicated().any():
        raise ValueError(f"{source} contains duplicate image_id values.")

    status = review["fov_triage"].astype("string").str.strip()
    is_pending = status.str.lower().eq("pending").fillna(False).astype(bool)
    review["fov_triage"] = status.str.upper().mask(is_pending, "pending")

    invalid = ~review["fov_triage"].isin(VALID_STATUSES)
    if invalid.any():
        values = review.loc[invalid, "fov_triage"].astype(object).tolist()
        raise ValueError(
            f"{source} contains invalid fov_triage values: "
            f"{sorted(map(str, values))}"
        )

    for column in ("reason", "reviewed_at"):
        review[column] = review[column].astype("string").fillna("")

    return review


def _read_duplicate_groups( duplicate_groups_csv: PathLike, image_ids: pd.Series ) -> pd.DataFrame:
    """Load duplicate-group assignments and verify coverage of requested IDs.

    Args:
        duplicate_groups_csv: CSV containing ``image_id`` and ``group_id``.
        image_ids: IDs that must have a duplicate-group assignment.

    Returns:
        A two-column DataFrame with normalized string IDs and group IDs.

    Raises:
        ValueError: If required columns are absent, IDs or group IDs are empty,
            IDs are duplicated, or any requested image lacks a group.
        FileNotFoundError: If ``duplicate_groups_csv`` does not exist.
    """
    groups = pd.read_csv(
        duplicate_groups_csv, dtype={"image_id": "string", "group_id": "string"}
    )
    required = {"image_id", "group_id"}
    missing = required - set(groups.columns)
    if missing:
        raise ValueError(
            f"Duplicate groups CSV is missing required columns: {sorted(missing)}"
        )

    groups = groups.loc[:, ["image_id", "group_id"]].copy()
    groups["image_id"] = groups["image_id"].str.strip()
    groups["group_id"] = groups["group_id"].str.strip()

    if groups["image_id"].isna().any() or groups["image_id"].eq("").any():
        raise ValueError("Duplicate groups CSV contains an empty image_id")
    if groups["image_id"].duplicated().any():
        raise ValueError("Duplicate groups CSV contains duplicate image_id values")
    if groups["group_id"].isna().any() or groups["group_id"].eq("").any():
        raise ValueError("Duplicate groups CSV contains an empty group_id")

    missing_ids = set(image_ids.astype("string")) - set(groups["image_id"])
    if missing_ids:
        raise ValueError(
            "Duplicate groups CSV does not cover image IDs: "
            f"{sorted(missing_ids)[:5]}"
        )

    return groups


def _write_review(review: pd.DataFrame, triage_csv: PathLike) -> None:
    """Persist review rows with a same-directory temporary file replacement.

    Writing the temporary file beside the target lets the final replacement
    be atomic on the same filesystem, avoiding a partially written review CSV
    if the process is interrupted during serialization.

    Args:
        review: Validated review table to write.
        triage_csv: Destination CSV path. Parent directories are created if
            they do not already exist.
    """
    path = Path(triage_csv)
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = path.with_name(path.name + ".tmp")
    review.loc[:, REVIEW_COLUMNS].to_csv(temporary_path, index=False)
    temporary_path.replace(path)


def _sync_review(metadata: pd.DataFrame, triage_csv: PathLike) -> pd.DataFrame:
    """Create or refresh the review CSV from already-loaded metadata.

    Shared by :func:`initialize_fov_triage` and
    :func:`next_fov_triage_batch` so the metadata is read only once per call.

    Args:
        metadata: Validated metadata from :func:`_read_metadata`.
        triage_csv: Review CSV to create or update.

    Returns:
        The complete review table in metadata order.

    Raises:
        ValueError: If the existing review CSV is invalid or contains IDs that
            are no longer flagged in the metadata.
    """
    flagged_ids = metadata.loc[metadata["fov_saturated"], ["image_id"]].copy()

    triage_path = Path(triage_csv)
    if triage_path.exists():
        existing = _validate_review(
            pd.read_csv(triage_path, dtype={"image_id": "string"}),
            triage_path,
        )
        stale_ids = set(existing["image_id"]) - set(flagged_ids["image_id"])
        if stale_ids:
            examples = sorted(stale_ids)[:5]
            raise ValueError(
                "Review CSV contains IDs no longer flagged in metadata "
                f"(examples: {examples}); reconcile them before continuing."
            )
    else:
        existing = pd.DataFrame(
            {column: pd.Series(dtype="string") for column in REVIEW_COLUMNS}
        )

    review = flagged_ids.merge(
        existing,
        on="image_id",
        how="left",
        validate="one_to_one",
        sort=False,
    )
    review["fov_triage"] = review["fov_triage"].astype("string").fillna("pending")
    review["reason"] = review["reason"].astype("string").fillna("")
    review["reviewed_at"] = review["reviewed_at"].astype("string").fillna("")
    review = review.loc[:, REVIEW_COLUMNS]

    _write_review(review, triage_path)
    return review


def initialize_fov_triage(metadata_csv: PathLike, triage_csv: PathLike) -> pd.DataFrame:
    """Create or refresh the review queue while preserving existing decisions.

    Every saturated image gets one row. Existing A/B/C decisions, reasons and
    timestamps are retained, and newly flagged images are added as
    ``pending``. If an existing review CSV contains IDs that are no longer
    flagged in the metadata, this raises an error rather than silently
    discarding annotations.

    Args:
        metadata_csv: Image metadata CSV containing the saturation flag.
        triage_csv: Path to create or update as the human-review CSV.

    Returns:
        The complete review table in metadata order.

    Raises:
        ValueError: If metadata or review data is invalid, or the review CSV
            contains IDs that are no longer flagged.
        FileNotFoundError: If ``metadata_csv`` does not exist.
    """
    return _sync_review(_read_metadata(metadata_csv), triage_csv)


def display_fov_triage_progress(
    metadata_csv: PathLike,
    triage_csv: PathLike,
    show: bool = True,
) -> Dict[str, Union[int, float, str]]:
    """Display review progress and confirm when all flagged images are done.

    Progress is calculated from the persisted review CSV, so images classified
    through duplicate-group propagation count as reviewed. Call this after
    saving each batch to redraw the current progress bar. When there are no
    pending rows, the display includes a completion confirmation.

    Args:
        metadata_csv: Image metadata CSV used to initialize or refresh the
            review queue.
        triage_csv: Human-review CSV maintained by this module.
        show: If True, render an HTML progress bar in a Jupyter notebook.
            Set False to only return progress values, such as in tests.

    Returns:
        A dictionary containing ``total``, ``reviewed``, ``remaining``,
        ``percent``, and a human-readable ``message``.

    Raises:
        ValueError: If metadata or review data is invalid.
        FileNotFoundError: If ``metadata_csv`` does not exist.
        ImportError: If ``show`` is True but IPython is unavailable.
    """
    review = initialize_fov_triage(metadata_csv, triage_csv)
    total = len(review)
    reviewed = int(review["fov_triage"].isin(VALID_DECISIONS).sum())
    remaining = total - reviewed
    percent = 100.0 if total == 0 else reviewed * 100.0 / total

    if total == 0:
        message = "No saturated images were flagged; nothing to review."
    elif remaining == 0:
        message = f"All {total} saturated images have been reviewed."
    else:
        message = f"{reviewed} reviewed; {remaining} images remaining."

    if show:
        from IPython.display import HTML, display

        html = (
            '<div role="progressbar" '
            f'aria-valuenow="{percent:.1f}" aria-valuemin="0" '
            f'aria-valuemax="100" '
            'style="border:1px solid #888;border-radius:4px;'
            'height:22px;max-width:520px;overflow:hidden;">'
            f'<div style="background:#2e8b57;width:{percent:.1f}%;'
            'height:100%;"></div></div>'
            f"<p>{reviewed}/{total} reviewed ({percent:.1f}%). "
            f"{message}</p>"
        )
        display(HTML(html))

    return {
        "total": total,
        "reviewed": reviewed,
        "remaining": remaining,
        "percent": percent,
        "message": message,
    }


def next_fov_triage_batch(metadata_csv: PathLike, triage_csv: PathLike,
    batch_size: int = 5,duplicate_groups_csv: Optional[PathLike] = None,
) -> pd.DataFrame:
    """Return the next pending batch for diagnosis-blind visual inspection.

    The review CSV is created or refreshed first. Pending images are returned
    in metadata order, and diagnosis/split columns are intentionally excluded
    so reviewers can judge usability without seeing target labels. Because
    reviewed images are no longer pending, calling this again after
    :func:`save_fov_triage_batch` yields the next batch.

    Args:
        metadata_csv: Image metadata CSV containing image paths and flags.
        triage_csv: Human-review CSV maintained by this module.
        batch_size: Maximum number of pending images to return. Defaults to 5.
        duplicate_groups_csv: Optional CSV with ``image_id`` and ``group_id``.
            When provided, only the first pending image of each duplicate
            group is returned.

    Returns:
        A DataFrame with ``image_id``, ``image_path``, any of ``width``,
        ``height``, ``fov_area_fraction`` that exist, plus ``fov_triage`` and
        ``reason``. If nothing is pending, an empty DataFrame with the same
        columns is returned (review finished).

    Raises:
        ValueError: If ``batch_size`` is less than one or either CSV is
            invalid.
        FileNotFoundError: If ``metadata_csv`` does not exist.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")

    metadata = _read_metadata(metadata_csv)
    review = _sync_review(metadata, triage_csv)
    pending_ids = set(review.loc[review["fov_triage"] == "pending", "image_id"])

    flagged = metadata.loc[
        metadata["fov_saturated"] & metadata["image_id"].isin(pending_ids)
    ]
    if duplicate_groups_csv is not None and not flagged.empty:
        groups = _read_duplicate_groups(duplicate_groups_csv, flagged["image_id"])
        flagged = (
            flagged.merge(
                groups,
                on="image_id",
                how="left",
                validate="one_to_one",
                sort=False,
            )
            .drop_duplicates("group_id", keep="first")
            .drop(columns="group_id")
        )

    flagged = flagged.head(batch_size)

    display_columns = [
        column
        for column in (
            "image_id",
            "image_path",
            "width",
            "height",
            "fov_area_fraction",
        )
        if column in flagged.columns
    ]

    if flagged.empty:
        return pd.DataFrame(columns=display_columns + ["fov_triage", "reason"])

    batch = flagged.merge(
        review[["image_id", "fov_triage", "reason"]],
        on="image_id",
        how="left",
        validate="one_to_one",
        sort=False,
    )

    return batch.loc[:, display_columns + ["fov_triage", "reason"]].reset_index(
        drop=True
    )


def display_fov_triage_batch(batch: pd.DataFrame,columns: int = 3,
    description: bool = False, show: bool = True, max_side: int = 1024,
) -> "Figure":
    """Load and display the fundus images of a review batch.

    Each image is loaded from ``image_path`` and titled with its image ID
    (and ``width x height`` when available). Diagnosis and split columns are
    never used. Large images are shrunk to ``max_side`` pixels for display
    only; files on disk are untouched.

    Args:
        batch: DataFrame with ``image_id`` and ``image_path`` columns,
            typically the result of :func:`next_fov_triage_batch`.
        columns: Number of images per row. Defaults to 3.
        description: If True, print the A/B/C category legend at the bottom of
            the figure so the reviewer can see it while deciding. Defaults to
            False.
        show: If True, call ``plt.show()``. Use False in scripts and tests.
            Defaults to True. In a notebook, assign the result
            (``fig = display_fov_triage_batch(...)``) to avoid showing the
            figure twice.
        max_side: Longest image side, in pixels, used for display. Defaults
            to 1024.

    Returns:
        The Matplotlib figure. For an empty batch it shows that there are no
        pending images.

    Raises:
        ValueError: If required columns are missing, ``columns`` or
            ``max_side`` is less than one, or an image path is empty.
        FileNotFoundError: If a referenced image does not exist.
        OSError: If an image exists but Pillow cannot read or decode it.
        ImportError: If Matplotlib or Pillow is unavailable.
    """
    if columns < 1:
        raise ValueError("columns must be at least 1")
    if max_side < 1:
        raise ValueError("max_side must be at least 1")

    required = {"image_id", "image_path"}
    missing = required - set(batch.columns)
    if missing:
        raise ValueError(f"Batch is missing required columns: {sorted(missing)}")

    from PIL import Image
    import matplotlib.pyplot as plt

    if batch.empty:
        figure, axis = plt.subplots(figsize=(6, 2))
        axis.text(0.5, 0.5, "No pending images to review", ha="center", va="center")
        axis.axis("off")
        figure.tight_layout()
        if show:
            plt.show()
        return figure

    images_to_display = []
    for _, row in batch.iterrows():
        image_id = str(row["image_id"])
        image_path_value = row["image_path"]
        if pd.isna(image_path_value) or not str(image_path_value).strip():
            raise ValueError(f"Image path is empty for image_id {image_id}")

        image_path = Path(image_path_value)
        if not image_path.is_file():
            raise FileNotFoundError(
                f"Image for image_id {image_id} was not found: {image_path}"
            )

        with Image.open(image_path) as image:
            display_image = image.convert("RGB")
        display_image.thumbnail((max_side, max_side))

        title = image_id
        if {"width", "height"} <= set(batch.columns):
            title += f"\n{row['width']} x {row['height']}"
        images_to_display.append((display_image, title))

    rows = ceil(len(images_to_display) / columns)
    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(4 * columns, 4 * rows),
        squeeze=False,
    )

    for axis, (image, title) in zip(axes.flat, images_to_display):
        axis.imshow(image)
        axis.set_title(title)
        axis.axis("off")

    for axis in list(axes.flat)[len(images_to_display):]:
        axis.axis("off")

    if description:
        figure.tight_layout(rect=(0, 0.12, 1, 1))
        figure.text(
            0.01,
            0.01,
            format_category_guide(),
            ha="left",
            va="bottom",
            fontsize=9,
            family="monospace",
        )
    else:
        figure.tight_layout()

    if show:
        plt.show()
    return figure


def save_fov_triage_batch(triage_csv: PathLike,
    updates: pd.DataFrame,
    duplicate_groups_csv: Optional[PathLike] = None,
    batch: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Save manual A/B/C decisions for reviewed images.

    Existing decisions can be corrected. Updates are validated against the
    current review queue and every saved row receives the current UTC time in
    ``reviewed_at``. ``pending`` is not accepted as a decision, and category
    ``C`` requires a non-empty reason. When ``updates`` omits ``image_id``,
    decision rows are paired with images in ``batch`` order. Nothing is
    written if validation fails.

    Args:
        triage_csv: Existing review CSV created by
            :func:`initialize_fov_triage` or :func:`next_fov_triage_batch`.
        updates: DataFrame with ``fov_triage`` and an optional ``reason``
            column. If it contains ``image_id``, IDs are used directly;
            otherwise ``batch`` must be supplied and decision rows are paired
            with its image IDs in order. Category letters are case-insensitive.
        duplicate_groups_csv: Optional CSV with ``image_id`` and ``group_id``.
            When provided, each decision (category, reason, timestamp) is
            applied to every row in the same duplicate group.
        batch: The DataFrame returned by :func:`next_fov_triage_batch` and
            shown for review. Required when ``updates`` omits ``image_id``.

    Returns:
        The full updated review table.

    Raises:
        FileNotFoundError: If the review CSV has not been initialized.
        ValueError: If updates are empty or malformed, batch IDs are absent
            or have a different row count, updates contain duplicate or
            unknown IDs or extra columns, use a category other than ``A``,
            ``B`` or ``C``, give category ``C`` without a reason, or assign
            conflicting categories within one duplicate group.
    """
    triage_path = Path(triage_csv)
    if not triage_path.is_file():
        raise FileNotFoundError(
            f"Review CSV does not exist: {triage_path}. Initialize it first."
        )

    review = _validate_review(
        pd.read_csv(triage_path, dtype={"image_id": "string"}),
        triage_path,
    )

    allowed_update_columns = {"image_id", "fov_triage", "reason"}
    if "fov_triage" not in updates.columns:
        raise ValueError("updates must contain a fov_triage column")

    unexpected = set(updates.columns) - allowed_update_columns
    if unexpected:
        raise ValueError(f"Unexpected update columns: {sorted(unexpected)}")

    if updates.empty:
        raise ValueError("Cannot save an empty review batch.")

    decisions = updates.copy()
    if "image_id" not in decisions.columns:
        if batch is None:
            raise ValueError(
                "Pass the displayed batch when updates omit the image_id column."
            )
        if "image_id" not in batch.columns:
            raise ValueError("The displayed batch must contain an image_id column.")
        if len(decisions) != len(batch):
            raise ValueError(
                "The number of updates must match the number of images in the batch."
            )
        decisions.insert(0, "image_id", batch["image_id"].to_numpy())
    elif batch is not None:
        if "image_id" not in batch.columns:
            raise ValueError("The displayed batch must contain an image_id column.")
        update_ids = decisions["image_id"].astype("string").str.strip().tolist()
        batch_ids = batch["image_id"].astype("string").str.strip().tolist()
        if update_ids != batch_ids:
            raise ValueError(
                "Update image IDs must match the displayed batch in the same order."
            )

    decisions["image_id"] = decisions["image_id"].astype("string").str.strip()
    decisions["fov_triage"] = (
        decisions["fov_triage"].astype("string").str.strip().str.upper()
    )

    if "reason" not in decisions.columns:
        decisions["reason"] = ""
    decisions["reason"] = decisions["reason"].astype("string").fillna("").str.strip()

    if decisions["image_id"].isna().any() or decisions["image_id"].eq("").any():
        raise ValueError("Updates contain an empty image_id.")

    if decisions["image_id"].duplicated().any():
        raise ValueError("Updates contain duplicate image_id values.")

    invalid = ~decisions["fov_triage"].isin(VALID_DECISIONS)
    if invalid.any():
        values = sorted(
            decisions.loc[invalid, "fov_triage"].dropna().astype(str).unique().tolist()
        )
        raise ValueError(f"Updates must use A, B, or C; got: {values}")

    missing_reason = decisions["fov_triage"].eq("C") & decisions["reason"].eq("")
    if missing_reason.any():
        ids = decisions.loc[missing_reason, "image_id"].astype(str).tolist()
        raise ValueError(f"Category C requires a reason; missing for: {ids[:5]}")

    unknown_ids = set(decisions["image_id"]) - set(review["image_id"])
    if unknown_ids:
        raise ValueError(
            f"Update contains IDs not in the review CSV: {sorted(unknown_ids)[:5]}"
        )

    reviewed_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    review_by_id = review.set_index("image_id")

    if duplicate_groups_csv is None:
        for row in decisions.itertuples(index=False):
            review_by_id.loc[row.image_id, "fov_triage"] = row.fov_triage
            review_by_id.loc[row.image_id, "reason"] = row.reason
            review_by_id.loc[row.image_id, "reviewed_at"] = reviewed_at
    else:
        groups = _read_duplicate_groups(duplicate_groups_csv, review["image_id"])
        review_groups = review[["image_id"]].merge(
            groups,
            on="image_id",
            how="left",
            validate="one_to_one",
        ).set_index("image_id")["group_id"]
        updates_with_groups = decisions.merge(
            groups,
            on="image_id",
            how="left",
            validate="one_to_one",
        )

        conflicting = updates_with_groups.groupby("group_id")["fov_triage"].nunique()
        if (conflicting > 1).any():
            raise ValueError(
                "Updates assign conflicting categories to images in the same "
                "duplicate group."
            )

        for row in updates_with_groups.itertuples(index=False):
            member_ids = review_groups.index[review_groups == row.group_id]
            review_by_id.loc[member_ids, "fov_triage"] = row.fov_triage
            review_by_id.loc[member_ids, "reason"] = row.reason
            review_by_id.loc[member_ids, "reviewed_at"] = reviewed_at

    review = review_by_id.reset_index().loc[:, REVIEW_COLUMNS]
    review = _validate_review(review, triage_path)
    _write_review(review, triage_path)

    return review
