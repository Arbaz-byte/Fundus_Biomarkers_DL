# APTOS 2019 preprocessing — official Kaggle download

This is the active preprocessing record for `data/raw/APTOS-2019-kaggle-competition/`. Dataset terms and sharing restrictions are summarized in [`DATASETS.md`](DATASETS.md).

## Status

The official download has `train_images/` with `train.csv`, and `test_images/` with `test.csv`; it has no supplied validation split. The train CSV has `id_code` and `diagnosis`; the test CSV has `id_code` only. Local source and image-metadata audits report no inventory, label, byte-hash, or measured-metadata mismatches between the old labeled folders and official training images. The old uploader's provenance and licence remain unverified. Per-image and resolution-by-grade tables remain local-only.

The approved local evaluation plan is to split only the labeled official training data into approximately 70% train, 15% validation, and 15% local test. Use a fixed seed and diagnosis-stratified grouping so confirmed exact and near-duplicate images stay together. The validation partition is for model and preprocessing choices; reserve the local test for one final evaluation after those choices are fixed. The official unlabeled competition test set remains sealed.

These are approximate proportions: duplicate groups cannot be divided, so realized sizes and grade proportions must be checked and recorded. APTOS provides no patient IDs, so duplicate grouping does not establish patient-level independence. The grade imbalance means per-grade estimates, especially for smaller grades, may be noisy; a split cannot guarantee zero bias. Report resolution distributions by partition as a shortcut diagnostic, but do not force resolution balancing without justification. Keep the per-image split manifest under git-ignored `data/processed/`.

All evidence in [`PREPROCESSING.md`](PREPROCESSING.md) belongs to the superseded MariaHerreroT copy. Do not copy its image counts, QA outcomes, mask rates, or chosen parameters into this document as current findings.

## Safe evaluation sequence

1. Run `python scripts/compare_aptos_sources.py` to compare old-copy versus official-training IDs, labels, and exact file-byte SHA-256 hashes. It checks the official `test.csv` schema and IDs but never reads or hashes official test images. Its per-ID report defaults to git-ignored `data/processed/aptos_source_comparison.csv`.
2. Run `python scripts/audit.py` or `notebooks/00_Dataset_audit.ipynb` to audit CSV schemas, image inventories, class balance, native resolutions, and resolution-by-grade counts. The audit profiles only the old labeled folders and official training images; its per-image tables are git-ignored. Notebook 00 loads existing audit outputs by default and supports an explicit `FORCE_REBUILD` to rerun profiling; it presents aggregate tables and plots only.
3. Review the class and resolution outputs locally. Treat any association between image acquisition metadata and grade as a potential shortcut, not a clinical conclusion. Do not publish the aggregate findings until sharing is cleared under the competition rules.
4. Create and verify approximate 70/15/15 train/validation/local-test partitions from the labeled official training data. Stratify by diagnosis while keeping confirmed duplicate groups intact. Record actual row, group, and per-grade counts; verify no duplicate group crosses partitions. Keep the official test set sealed.
5. Review representative training images locally across the observed resolution and framing groups. Save image-bearing QA outputs only under git-ignored `data/processed/`.
6. Evaluate the existing crop, pad, and resize functions against the new training images and synthetic tests. Measure mask failures, geometry preservation, and output quality before choosing or changing a pipeline.
7. Rebuild the cache and repeat the source-cue analysis using only the verified train and validation partitions. Do not use the local test partition to tune preprocessing, select models, or set thresholds.
8. Record measured results and decisions here. Do not publish APTOS images or transformed examples; see [`DATASETS.md`](DATASETS.md).

## Per-image threshold and cache implementation

The official-source threshold experiment is documented in [`notebooks/03a_saturated_fov_exploration.ipynb`](../notebooks/03a_saturated_fov_exploration.ipynb). Reusable corner statistics, threshold selection, mask status, and preprocessing helpers are in `src/fundus/features/fov_threshold.py`; `RULE_PARAMS` records the rule constants. The rule uses `max(10, ceil(pooled corner p95) + 3)` only when all four corner medians are at most 40 and their spread is at most 8; otherwise it keeps threshold 10. The existing FOV mask, crop, and pad behavior are unchanged.

The experiment rescued 129 of 164 threshold-10 saturated masks; 35 images at 640 × 480 remained full-frame. A diagnosis-blind review of 30 overlays recorded 18 OK, 12 BORDERLINE, and 0 FAIL. The rule changed two of 55 controls by more than 2 % (maximum 5.05 %), so those controls still need review before the rule is considered fully validated.

### Frozen cache

`src/fundus/caching.py` builds a fixed-size cache under `data/frozen/aptos_<size>px_rule/`. It writes split subfolders, `manifest.csv`, and `config.json`; the manifest records the chosen threshold, mask status, crop geometry, source dimensions, and FOV measurements. The config records the build settings, including the rule parameters, split selection, and cache version. Existing cache files are preserved on rerun unless `overwrite` is requested, and a settings mismatch is rejected unless overwrite is explicit.

`scripts/cache_preprocessed.py` is the command-line entry point. Its defaults use the official split manifest, flat source-image layout, 512 px output, and train/validation only. `--dry-run` limits the build to 25 images and uses a separate `_dryrun` folder. `--allow-test` is required before selecting the local test split; do not use it for tuning. Examples:

```bash
python scripts/cache_preprocessed.py --size 512 --dry-run
python scripts/cache_preprocessed.py --size 512 --n-jobs 4
python scripts/cache_preprocessed.py --size 256 --n-jobs 4
```

### Resolution planning and cue test

- `src/fundus/size_planning.py` compares candidate cache sizes using retina-resolution coverage and upscaling, sample-based build-time and PNG-size estimates, RAM/batch-memory estimates, and relative compute. The estimates are planning aids: sample costs are extrapolated to the dataset, and parallel time assumes ideal scaling.
- `src/fundus/cue_test.py` profiles cached images using the per-image threshold in the cache manifest. It provides duplicate-group-aware cross-validation helpers to measure whether simple image features still predict grade or source-resolution family after preprocessing. Labels are used only to score the cue, not to choose the preprocessing.
- `tests/conftest.py` adds `src/` and `tests/` to the test import path. `tests/synthetic.py` generates fundus-like images and a small dataset so these tests need no APTOS files.

| Test file | Coverage |
|---|---|
| `tests/test_caching.py` | Image indexing, per-image/fixed thresholds, split protection, cache contents, overwrite/resume behavior, and parallel consistency |
| `tests/test_cache_preprocessed.py` | CLI defaults, dry-run output, optional duplicate-group columns, and explicit test-split opt-in |
| `tests/test_size_planning.py` | Coverage/upscaling calculations, deterministic sampling, memory estimates, and cost-table composition |
| `tests/test_cue_test.py` | Cached-image profiling, grouped splits, grade/source tests, and cue-test summaries |
| `tests/test_fov_threshold.py` | Threshold-rule behavior and rule-parameter defaults |

These focused tests use synthetic inputs; they do not replace validation on the full official dataset.

The cache and helper tests do not establish that the pipeline is validated on the full official dataset. Review the two affected controls, run the focused tests and a dry run, then build and verify the train/validation cache and record the cue-test results. Do not use the official test set for cache selection or cue-test analysis. The 256-pixel size, interpolation, and optional enhancement methods remain to be evaluated separately.

## Findings

The source-comparison report establishes that the old labeled image files are byte-identical to images in official `train_images`, with matching labels. The old copy's `test` partition is not the official competition test set. The local metadata audit found grade imbalance and a resolution-grade association; treat the latter as a potential shortcut, not a clinical conclusion. Exact class and resolution counts remain in the git-ignored audit outputs and are not cleared for public release.

The official-source metadata-shortcut rerun is complete in `notebooks/02_metadata_shortcut_test.ipynb`. The 13 whole-image measurements reached grouped 5-fold CV QWK **0.685 ± 0.030** and validation QWK **0.682** on 2,562 training and 549 validation images. Geometry-only CV QWK was 0.558, geometry plus dark-border fraction was 0.597, and exact-resolution lookup reached validation QWK 0.599. FOV-valid framing reached CV QWK 0.593 and FOV colour/sharpness reached 0.668, using 2,423 training and 524 validation rows after saturated-mask exclusion. These findings indicate that acquisition, framing and image-statistic shortcuts are substantial; they do not identify the camera or clinic, establish a lesion signal, or demonstrate CNN shortcut use.

### 2026-12-19 — Saturated-FOV threshold experiment

The experiment in `notebooks/03a_saturated_fov_exploration.ipynb` found 164 images saturated at threshold 10 (126 at 2588 × 1958, 35 at 640 × 480, and 3 at 1476 × 1117). A global threshold of 20 rescued 129 but changed 7 of 55 control masks by more than 2 % (maximum 14.57 %). The per-image corner rule rescued the same 129 and changed 2 of 55 controls by more than 2 % (maximum 5.05 %). The 35 remaining images are retained and flagged `full_frame`; their frame-wide FOV measurements are not interpreted as retinal-only. The rule leaves padding behavior unchanged, and the padding/source cue remains to be tested.

## Open tasks

- [x] Rewrite `scripts/create_aptos_split.py` to read only official `train.csv` and `train_images/`, emit a local git-ignored 70/15/15 manifest, and report actual split/class/group counts.
- [x] Add focused tests for official-source indexing, deterministic assignments, class stratification, duplicate-group isolation, and validation of malformed/missing inputs before generating the production manifest.
- [ ] Run the focused split tests in the configured project environment, inspect actual split/class/group counts, and review the generated local manifest before using it.
- [ ] Review the local resolution-by-grade table and decide which source-cue checks should be run after the official-source split is fixed.
- [x] Profile threshold-10 saturated, near-saturated, and control images; compare global and per-image thresholds and review 30 diagnosis-blind overlays in notebook 03a.
- [ ] Inspect the two controls changed by more than 2 % under the per-image rule; resolve the provisional mask decision.
- [x] Integrate the rule into cache generation; record its constants in `config.json` and the chosen threshold and `mask_status` in `manifest.csv`.
- [ ] Integrate the per-image rule into raw metadata generation and regenerate the development metadata.
- [ ] Run the focused cache, size-planning, and cue-test tests, then run a cache dry run.
- [ ] Build and verify the train/validation cache; compare metadata and cache outputs, verify the expected full-frame count, and rerun the source-cue test.
- [ ] Validate preprocessing determinism, output shape, value range, and geometry on the new source.
