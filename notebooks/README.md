# Notebooks

Naming: `NN_topic.ipynb`, lowercase, one question per notebook; the requested Day 00 entry is `00_Dataset_audit.ipynb`. Reusable code goes to `src/fundus/`; notebooks only call it and interpret results.

## Index

| Notebook | Question | Status |
|---|---|---|
| [00_Dataset_audit](00_Dataset_audit.ipynb) | Do the old and official sources reconcile, and how do grades and native resolutions relate? | audit complete locally; outputs ignored; review before 01 |
| 01_image_variation | How much do the images differ, and does it line up with the grade? | rerun required after 00 and a new official-source split |
| 02_metadata_shortcut_test | How well does metadata alone predict the grade? | complete on the official split; CV QWK 0.685 ± 0.030, validation QWK 0.682 |
| 03_preprocessing_design | Does retina detection work across the new training images? | initial mask QA complete; threshold-10 findings are extended by 03a |
| 03a_saturated_fov_exploration | Can a label-free per-image threshold correct saturated FOV masks without damaging controls? | experiment and 30-overlay review complete; cache integration is in place; inspect two affected controls and integrate into raw metadata before full validation |
| 03b_contrast_exploration | How do CLAHE settings and other variants change label-free statistics? | exploratory; rerun on new source before using |
| 03c_cache_and_cue_test | Is the cache correct, what does it cost, and how much of the source cue survives preprocessing? | Part A plans, builds, and checks the frozen cache; Part B measures residual grade/source cues with grouped cross-validation. Code and synthetic tests are in place; full official train/validation run and results are pending. |
| 04_cnn_fundamentals | Do I understand convolution, shapes and training well enough to debug a CNN? | planned (T-04 to T-06) |
| 05_baseline_transfer_learning | How well does a fine-tuned ResNet do on the frozen split? | planned (T-07) |
| 06_per_source_evaluation | How much of the score survives per source and on the source-matched subset? | planned (T-08) |
| 07_enhancement_ablation | Does CLAHE or local-contrast enhancement help at all, under a leak-free protocol? | planned (Sprint 2) |
| 08 and later | Vessel segmentation, biomarkers, cross-dataset tests | see docs/ROADMAP.md |

## Standards for every notebook

1. Top cell: question, inputs, outputs, rules, run order.
2. One import cell, one configuration cell. Paths relative to the project root; print project-relative paths only.
3. Section order: what we do, code, observation, interpretation. Numbers in text must match the printed output.
4. Use official test images for nothing until final evaluation; derive validation only from labeled training data.
5. Save only publication-cleared aggregate results to `reports/`. Keep APTOS-derived per-image tables and any uncleared aggregate outputs in git-ignored `data/processed/`.
6. Before committing: Restart kernel and Run All; check text against output; make sure no personal paths (search for `/Users/`) and clear all dataset-image outputs. The Kaggle competition rules do not provide a small-sample exception for image examples. Use synthetic or separately licensed images for public demonstrations.
7. For FOV threshold changes, use notebook 03a and `src/fundus/features/fov_threshold.py`; rerun `tests/test_fov_threshold.py`, inspect the affected controls, verify threshold/status in both metadata and cache outputs, then rerun notebook 03c. The remaining 35 `full_frame` images are retained for training and excluded only from retinal-only FOV analyses unless a separately justified decision changes that policy.

The cache workflow uses `src/fundus/caching.py` through `scripts/cache_preprocessed.py`. It defaults to train/validation, writes a manifest and config alongside the fixed-size images, and requires an explicit flag to include the local test split. `src/fundus/size_planning.py` estimates coverage and resource costs before choosing a size; `src/fundus/cue_test.py` profiles the cached images and evaluates whether simple features still predict grade or source. These helpers do not themselves validate the full-data cache or establish CNN performance; record those findings only after running the notebook on the approved train/validation data.

## Exploration policy

Trying settings and plotting them is real experimentation and is encouraged. Rules: keep the code (never delete an experiment; move it to a notebook named `NNb_<topic>`), mark the notebook "exploratory, no decision", write down the parameters tried, save only aggregate results, and make the *choice* later with a leak-free protocol (see docs/ROADMAP.md, Sprint 2). A notebook must always run from a clean kernel: no cell may depend on a variable defined in deleted code.

