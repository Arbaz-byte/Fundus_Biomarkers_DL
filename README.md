# Fundus_Biomarkers_DL

Deep learning and physics-based biomarker analysis of retinal fundus images, using the official APTOS 2019 Kaggle competition download under its competition rules.

> Research code, not a medical device. Nothing here is validated for clinical use.

## Status (re-baselined 2026-11-14)

| Phase | Focus | Status |
|---|---|---|
| 0 | Repository and data policy | done; Day 00 source audit complete |
| 1a | Image-variation audit and metadata shortcut test (notebooks 01, 02) | official-data rerun complete; notebook 02 validation and shortcut findings recorded |
| 1b | Preprocessing and baseline CNN | prior data-dependent results superseded; restart after dataset intake audit |
| 2 | Training pipeline, imbalance handling, enhancement ablation | not started |
| 3 | Vessel segmentation (DRIVE) | not started |
| 4 | Vessel biomarkers and statistics | not started |
| 5 | Cross-dataset generalisation and artifact audit | not started |
| 6 | Packaging and write-up | not started |

The task board with owners, dates and acceptance criteria is in [docs/ROADMAP.md](docs/ROADMAP.md). The dated work log is [docs/LOG.md](docs/LOG.md); design choices are in [docs/DECISIONS.md](docs/DECISIONS.md).

## Current status: fresh dataset baseline

The active source is the [official APTOS 2019 Kaggle competition download](https://www.kaggle.com/competitions/aptos2019-blindness-detection/data), obtained 14 November 2026 and stored locally under `data/raw/APTOS-2019-kaggle-competition/`. It provides train and test partitions, with no supplied validation set. The local Day 00 audit and fixed official train/validation/local-test split are complete. Notebook 01 profiles the official development set, and notebook 02 reports a metadata-only shortcut analysis.

The local ID, label, and exact-byte comparison confirms the old copy is the same labeled image pool as official `train_images`; it is not additional data, and its folder named `test` is not the Kaggle competition test set. The metadata audit found class imbalance and grade/resolution association; detailed tables remain local-only under ignored `data/processed/`. The official-source shortcut rerun used 2,562 train and 549 validation images: the locked 13-feature model reached CV QWK **0.685 ± 0.030** and validation QWK **0.682**, while exact-resolution lookup reached validation QWK **0.599**. FOV-valid analyses used 2,423 train and 524 validation rows. See [docs/DATASETS.md](docs/DATASETS.md), [notebooks/02_metadata_shortcut_test.ipynb](notebooks/02_metadata_shortcut_test.ipynb), and [docs/LOG.md](docs/LOG.md).

## Preprocessing

The preprocessing workflow now includes a per-image FOV threshold rule, a frozen cache builder, cache-size planning, and helpers for testing residual grade/source cues. The code and synthetic tests are in place, but the official-data cache and cue test still need to be run and reviewed before these results can guide model training. The official test set remains sealed. See [docs/APTOS_PREPROCESSING.md](docs/APTOS_PREPROCESSING.md); the old-copy analysis is archived in [docs/PREPROCESSING.md](docs/PREPROCESSING.md).

### 19 December 2026 · Saturated-FOV threshold experiment

- Found that 164 official train/validation images are flagged saturated at threshold 10: 126 at 2588 × 1958, 35 at 640 × 480, and 3 at 1476 × 1117.
- A global threshold is rejected: t=20 rescues 129 images but changes 7 of 55 control masks by more than 2 % (maximum 14.57 %).
- Added a diagnosis-blind, label-free per-image rule in `src/fundus/features/fov_threshold.py`: dark and uniform corners use `max(10, ceil(pooled corner p95) + 3)`; otherwise threshold 10 is retained. The rule rescues 129 images and leaves 35 still saturated, all at 640 × 480.
- Diagnosis-blind overlay review of 30 rescued/still-saturated examples produced 18 OK and 12 BORDERLINE samples, with 0 FAIL. Keep and flag the remaining 35 full-frame images as `full_frame`; do not drop or repair them. Keep t=10 for preprocessing fallback.
- Focused tests pass in `tests/test_fov_threshold.py` (`24 passed`). Next work is to inspect the two controls changed by more than 2 %, integrate the rule into metadata generation, rebuild caches, and rerun the cue test.

### 21 December 2026 · Cache and cue-test tooling

- Added `src/fundus/caching.py` and `scripts/cache_preprocessed.py` to build a size-specific frozen cache with a manifest and config. Train and validation are selected by default; the per-image FOV threshold is recorded per image, and test caching requires explicit opt-in.
- Added `src/fundus/size_planning.py` to compare candidate sizes by native-resolution coverage, upscaling, estimated time and disk use, memory, and relative compute. Timing and storage are extrapolated from a sample; parallel time assumes ideal scaling.
- Added `src/fundus/cue_test.py` for cached-image profiling and grouped cross-validation tests of grade and source predictability. Labels are used to measure cues, not to choose preprocessing.
- Added synthetic test fixtures and focused tests for the cache CLI, caching, size planning, and cue-test helpers. These use generated fundus-like images rather than APTOS data.
- **Next:** review the two affected controls, run the focused tests and a cache dry run, then build and verify the official train/validation cache and record the cue-test results. No official-data cache or cue-test result is claimed here.

## Repository layout

```
configs/        default.yaml and local split manifests (git-ignored)
data/           local data only, git-ignored (see data/README.md)
docs/           ROADMAP, LOG, DECISIONS, APTOS_PREPROCESSING, DATASETS, DATA_POLICY, AUDIT_CHECKLIST
                PREPROCESSING is the archived analysis of the superseded source
notebooks/      00_Dataset_audit, 01_image_variation, 02_metadata_shortcut_test, 03_preprocessing_design,
                03a_saturated_fov_exploration, 03b_contrast_exploration (exploratory), 03c_cache_and_cue_test
reports/        aggregate results and figures only (see reports/README.md)
scripts/        compare_aptos_sources.py, audit.py, create_aptos_split.py, evaluate_aggregate.py, cache_preprocessed.py
src/fundus/
  __init__.py
  caching.py          builds the preprocessed image cache (train and val only by default)
  cue_test.py         profiles cached images and evaluates residual grade/source cues
  size_planning.py    estimates cache coverage, resource use, and preprocessing cost
  datasets/           dataset adapters
  duplicates.py       near-duplicate image grouping
  features/           fov_threshold.py (corner-based threshold rule), image_metadata.py (image and field-of-view measurements), shortcut.py (shortcut-test helpers)
  metrics.py          evaluation metrics
  models/             model code (filled in Sprint 1, T-05)
  preprocessing.py    crop, pad, resize and the optional contrast variants
  splits.py           split helpers
tests/          cache, cue-test, size-planning, FOV-threshold, image-metadata, preprocessing, shortcut, duplicate, and split tests
.gitignore  LICENSE  pyproject.toml  README.md  requirements.txt
```

Present on a working machine but git-ignored: `FDL-env/`, `.pytest_cache/`, `src/fundus.egg-info/`, `data/`.

## Setup

```bash
python -m venv .venv                # Python 3.10 or newer
source .venv/bin/activate           # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
pytest -q
```

## Reproduce the results so far

1. Read [docs/DATASETS.md](docs/DATASETS.md) and review notebook 00's local-only audit.
2. Create and verify a local train/validation split from official labeled training data only; keep the official test set sealed.
3. Rerun notebooks 01 and 02 against the new split; then re-evaluate preprocessing in notebook 03.
4. Rebuild local caches and rerun downstream analyses only after the intake, split, and preprocessing checks pass.

## Design principles

- One adapter per dataset; every adapter returns `path`, `label`, `patient_id`, `site`.
- Splits are frozen in a manifest file. The **test partition is sealed** and used once, at the end.
- APTOS has no patient IDs, so its splits are image-level. Near-duplicate images are kept together.
- Metrics: quadratic weighted kappa (primary), macro-F1, balanced accuracy. Measure class balance on the active source before selecting baselines or interpreting accuracy.
- Evaluation scripts can output aggregate metrics only, so they can run on sensitive data without exporting it.

## Limitations

- Image-level splits only; images from the same patient may sit in different partitions.
- The official Kaggle competition rules govern the active download. Do not publish APTOS images or transformed examples; keep per-image data and split manifests local. Aggregate results, figures, model artifacts, and code sharing have separate conditions; see [docs/DATASETS.md](docs/DATASETS.md).
- Metadata analyses are indirect probes of shortcut risk, not proof about any CNN.

## Licence

**Code:** MIT (see [LICENSE](LICENSE)); this covers code only. For code that qualifies as Kaggle Competition Code, rule 8 also describes where public code must be shared and requires an OSI-approved licence permitting commercial use; MIT meets the licence-type condition but does not by itself meet the Kaggle sharing-location condition.

**Data:** The active dataset is the official APTOS 2019 Kaggle competition download. Its use is governed by the [competition rules](https://www.kaggle.com/competitions/aptos2019-blindness-detection/rules), including non-commercial-use and data-security restrictions. Do not publicly display source or transformed images without explicit written permission. MIT applies to code only, not dataset contents.
