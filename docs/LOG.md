# Work log

One entry per working day: what I did, what broke, what I learned, what is next. Fill the bracketed parts yourself; they are about your days, which I cannot see.

> Entries through 13 Nov describe the MariaHerreroT third-party pre-split copy unless stated otherwise. Their data-dependent findings are historical and superseded, not results for the active official Kaggle competition download.

## 2026-10-20
- Created the repository (public) with the structure, MIT licence, data policy and `.gitignore`.
- Added topics and pinned the repository.

## 2026-10-25 to 2026-10-27
- Downloaded APTOS-2019 (9 GB, pre-split download) into `data/raw/APTOS-2019/`.
- [Describe: how the split was created, how long the download took, any problems.]
- Added `scripts/create_aptos_split.py` and `configs/splits/aptos_v1.csv`.

## 2026-10-28
- First versions of the image-variation and metadata-shortcut notebooks executed.
- **Historical third-party/pre-split result:** metadata alone predicted the grade (CV QWK 0.698, validation 0.692); resolution alone gave 0.594 as a lookup table. This entry is superseded by the 8 December 2026 official-source rerun.
- [What I learned / what surprised me.]

## 2026-10-30
- Restructured into two notebooks; moved reusable code to `src/fundus/` (`features/image_metadata.py`, `features/shortcut.py`, `duplicates.py`) with tests.
- Added field-of-view measurements (`fov_*`) because whole-image colour and native sharpness are tied to border size and pixel count.
- Cleaned stale outputs and re-ran both notebooks. [Record: how long profiling took, whether any numbers in the text differed from the output and what I changed.]
- [Record what the FOV correlations showed: do they remove the tie to width and border?]
- Next: T-02, preprocessing design (docs/ROADMAP.md).

## 2026-11-05
- Ticket: T-02 (carried over from 6 Nov)
- Done: reviewed every function in preprocessing.py; wrote docs/PREPROCESSING.md; found and fixed two problems (plain-blur border artifact in local-average subtraction, wrong colour conversion in CLAHE); added tests.
- FOV mask review: [OK / BORDERLINE / FAIL counts, failing IDs, or "not done yet"]
- Learned: padding re-creates a camera-dependent black bar, so cropping does not remove the source cue by itself.
- Corrected two sentences in notebook 01 (square images still have about 21% dark corners).
- Next: T-03 (6 Nov)

## 2026-11-05 to 2026-11-06
- T-02: reviewed preprocessing.py function by function; documented in docs/PREPROCESSING.md; fixed local-average subtraction (mask-normalised blur) and checked CLAHE colour conversion; FOV mask review: 15 OK, 9 borderline, 6 fail (all 2588x1958, mask = whole frame).

## 2026-11-07
- Ticket: T-03
- Done: YES
- Saturated masks (area >= 0.99): [count, by resolution, share by grade]
- Cache: [images, minutes, MB]; cue test: [grade QWK raw vs cached; source balanced accuracy vs chance]
- Next: T-04

## 2026-11-08 to 2026-11-09
- On vacation, no work.

Next action on return (Tue 10 Nov): re-entry check, then [T-03 unfinished items / T-04].


## 2026-11-12
- Block 0: orientation. Read START_HERE and the guided tour.
- Theory covered so far: CNN basics (filters, feature maps, pooling) and autograd only.
- Not covered yet: loss and softmax in depth, backprop derivation, Dataset/DataLoader, optimization.
- Questions I still have: [write them here]
- Next: Sat 14 Nov, Block 1 (backprop and autograd from scratch).

## 2026-11-14 — Day 00: official-source reset
- Downloaded the official APTOS 2019 Kaggle competition package from the [competition data page](https://www.kaggle.com/competitions/aptos2019-blindness-detection/data) into `data/raw/APTOS-2019-kaggle-competition/`.
- The official `train.csv` contains labels; `test.csv` contains IDs only. There is no supplied validation folder.
- The local source-comparison report confirms that IDs, labels, and exact file bytes in the old labeled folders match official `train_images`. The old copy's `test` folder is part of official training data, not the competition test set. This does not verify the old uploader's provenance or licence.


## 2026-11-17 — Day 00: audit workflow and documentation complete

- Completed `scripts/compare_aptos_sources.py` and `scripts/audit.py` for reconciling the old copy with the official APTOS download and profiling labeled images. The official test CSV schema/IDs may be inspected, but official test-image files are never opened, hashed, decoded, or profiled.
- Added documentation to both scripts and the focused tests in `tests/test_compare_aptos_sources.py`, `tests/test_audit.py`, and `tests/test_image_metadata_fov.py`, clarifying purpose, inputs, outputs, test setup, and expected behavior.
- Completed `notebooks/00_Dataset_audit.ipynb` as the aggregate-only audit walkthrough. It loads existing audit outputs when available, supports an explicit `FORCE_REBUILD` refresh, and presents aggregate tables and plots without saving image examples or per-image output in the notebook.
- The local audit found no CSV/image inventory, ID, label, byte-hash, or measured-metadata mismatches. It confirms class imbalance and a resolution-grade association that I will treat as a potential shortcut, not a clinical conclusion. Detailed tables remain local under git-ignored `data/processed/aptos_dataset_audit/`.
- Python syntax checks and `git diff --check` passed for the documentation updates. Pytest was not rerun as part of this docstring pass. Before committing, clear local notebook outputs and keep audit tables and per-image data out of Git.

## 2026-11-19 — Official APTOS split plan and implementation

- Decided to partition the labeled official training set into approximate 70% train, 15% validation, and 15% local test. Validation will guide model/preprocessing choices; the local test is reserved for final evaluation, and the unlabeled competition test set remains sealed.
- Updated `docs/DECISIONS.md` and `docs/APTOS_PREPROCESSING.md` with the split method, duplicate-group constraint, local-only manifest policy, and limitations: no patient IDs, approximate proportions, imbalanced/rare grades, and no guarantee of zero bias.
- Reworked `scripts/create_aptos_split.py` for the official `train.csv` and `train_images/`, with diagnosis-stratified group folds, duplicate grouping, inventory checks, and conflict reporting. Added `tests/test_create_aptos_split.py` for reproducibility, split proportions, duplicate isolation, retained conflicting labels, overwrite protection, and ensuring official test images are not read.
- Added fuller descriptions and type annotations to the duplicate-group and split tests/functions.
- Syntax checks and `git diff --check` passed. The focused pytest run could not start because `pytest` is not installed in the active Python environment. Next: run the tests in the project environment, inspect the realized split and class/group counts, and review the local manifest before using it.

## 2026-11-23 — APTOS split dataset documentation

- Added complete module and function docstrings to `scripts/aptos_split_dataset.py`, covering manifest loading, official-label validation, image lookup, copy/link placement, dataset building, output verification, summaries, and CLI arguments.
- Updated `tests/test_aptos_split_dataset.py` with a corrected module description and run command, a documented temporary-project fixture helper, and concise docstrings for the happy-path, failure, overwrite, symlink, leakage, and real-data checks.
- Python syntax compilation passed for both files. The focused pytest run could not start because `pytest` is not installed in the available Python environment. Next: run the APTOS split test suite in the project environment.

## 2026-12-03 — Saturated-FOV image triage workflow

- Added `src/fundus/features/fov_triage.py` to initialize and maintain a separate review CSV for saturated-FOV images, display diagnosis-blind image batches, validate A/B/C annotations, preserve UTC review timestamps, and share decisions across confirmed duplicate groups.
- Added review progress reporting with a completion confirmation and support for saving category/reason rows in displayed batch order without manually entering image IDs.
- Added `tests/test_fov_triage.py` for queue creation and resumption, duplicate-group handling, annotation validation, image display, and progress/completion behavior.
- The notebook review loop is present in `notebooks/01_image_variation.ipynb`; that notebook currently has broader uncommitted changes and is being kept out of this focused commit.
- Python syntax compilation and focused whitespace checks passed. Pytest was not available in the command environment for this run; execute `pytest tests/test_fov_triage.py` in the project environment.

## 2026-12-04 — Official APTOS image variation findings and FOV review

- Updated `notebooks/01_image_variation.ipynb` with analysis of the official APTOS development set (3,111 images). Resolution and image-acquisition characteristics are strongly associated with diagnosis grade, indicating a meaningful source/metadata shortcut risk; these observational associations are not evidence of a clinical signal.
- The resolution groups have substantially different grade mixes. Within-resolution checks reduce many of the overall associations, but blue-channel and border measurements remain associated with grade in the 2,588 × 1,958 group. Treat these as possible acquisition or sub-source cues, not causal findings; the source-matched groups are limited and external validation remains important.
- The automatic FOV mask flags 164 images (5.3%). Their `fov_*` measurements are not treated as retinal-only statistics, leaving 2,947 images for FOV analyses; the images themselves and whole-image measurements are retained.
- Completed diagnosis-blind manual review of all 164 flagged images: 126 A (usable; boundary detector missed the field), 38 B (tightly framed but usable), and 0 C (confirmed unusable). No images are currently recommended for exclusion.
- The generated metadata CSV (`data/processed/aptos_development_image_metadata.csv`) records the automatic `fov_saturated` flag. Manual decisions are kept separately in `data/processed/qa/aptos_development_fov_triage.csv`; these QA annotations are not model inputs. Keep A/B images in ordinary CNN training and evaluation, and exclude saturated rows only from analyses requiring valid retinal-only FOV measurements. Any future C-based exclusion should be a separate documented training comparison, not a silent change to validation/test.
- Recommended next evidence: report CNN performance by resolution/source-sensitive groups, investigate within-resolution cues with a clinical collaborator, and use external data to assess generalisation.

## 2026-12-08 — Official metadata shortcut analysis complete

- Re-ran `notebooks/02_metadata_shortcut_test.ipynb` on the official APTOS competition download using the frozen split manifest `configs/splits/aptos_official_split_v1.csv`.
- The realized analysis cohort contains 2,562 training and 549 validation images. The sealed local-test partition was not loaded or used.
- The locked HistGradientBoosting model (50 leaves, learning rate 0.1, 200 iterations) achieved grouped 5-fold training CV QWK **0.685 ± 0.030** and one-time validation QWK **0.682**. Validation macro-F1 was 0.450, balanced accuracy 0.452, and accuracy 0.690.
- Majority and stratified-random validation baselines reached QWK 0.000 and 0.033, respectively. The full classification report shows strong No DR recall (0.933) but weak Severe (0.167) and Proliferative (0.068) recall.
- An exact-resolution lookup reached validation QWK **0.599**, or 88% of the 13-feature model's validation QWK. Geometry alone reached CV QWK 0.558; geometry plus dark-border fraction reached 0.597. Whole-image content reached 0.687, and all 13 whole-image features reached 0.685.
- The FOV-valid analysis excluded 164 saturated-FOV images overall, leaving 2,423 training and 524 validation rows. FOV framing reached CV QWK 0.593, FOV colour and sharpness reached 0.668, and all 13 whole-image plus FOV features reached 0.693.
- Duplicate scanning found 2,993 groups across 3,111 development images. No detected near-duplicate group crossed train and validation, so 0 validation images had a detected twin in training.
- Within-resolution FOV-valid results showed residual signal in 2588 × 1958 (QWK 0.368; 325 images) and 2416 × 1736 (QWK 0.176; 531 images). These resolution labels are proxies, not confirmed clinic or camera identifiers.
- Updated the notebook markdown cells and final conclusion to match this official-source run. Preserved the historical third-party and pre-split values only in their clearly historical locations.

## 2026-12-13 — FOV mask review and decision

- Reviewed the 29 selected mask/crop examples in `notebooks/03_preprocessing_design.ipynb`: 17 OK, 4 BORDERLINE, and 8 FAIL. The failures were `2d552318eb07` (474x358), `78d53c82a23e` (640x480), and `0097f532ac9f`, `02358b47ea89`, `0551676cc2aa`, `05b1bb2bdb81`, `07f5d7baf907`, `08c17a2d95b7` (all 2588x1958). The common issue was that the mask covered nearly the full frame instead of isolating the visible FOV, often retaining dark peripheral background.
- Kept threshold 10 and current crop behavior; retained all images and the `fov_saturated` QA flag. The 29-image sample is not sufficient evidence to select a replacement threshold. See D-010 in `docs/DECISIONS.md`; any threshold experiment remains separate and should include matched controls and diagnosis-blinded overlay review.

## 2026-12-19 — Saturated-FOV threshold experiment and implementation

- **Findings:** `notebooks/03a_saturated_fov_exploration.ipynb` profiled the 164 saturated, 17 near-saturated, and 55 control images selected without diagnosis labels. At threshold 10, saturation was concentrated in 126 images at 2588 × 1958, 35 at 640 × 480, and 3 at 1476 × 1117. The 2588 × 1958 and 1476 × 1117 saturated corners were dark and uniform (median 14 and 20.5), while same-camera controls were near 7.
- **Candidate comparison:** a global t=20 rescues 129 images but changes 7 of 55 control mask areas by more than 2 % (maximum 14.57 %). Higher thresholds damage more controls. The per-image corner rule rescues the same 129 images (78.7 %) while changing 2 of 55 controls by more than 2 % (maximum 5.05 %). Median control padding remains unchanged.
- **Decision:** adopt the per-image rule as the candidate mask threshold for every image: threshold is `max(10, ceil(pooled corner p95) + 3)` only when all four corner medians are at most 40 and corner spread is at most 8; otherwise retain threshold 10. The rule is diagnosis-blind and leaves preprocessing/cropping unchanged. It does not remove padding bars.
- **Overlay review:** 30 diagnosis-blind examples were reviewed and recorded in `data/processed/qa/threshold_overlay_review.csv`: 18 OK, 12 BORDERLINE, 0 FAIL. Among the 24 rescued examples: 16 OK and 8 BORDERLINE. Among the 6 still-saturated examples: 2 OK and 4 BORDERLINE.
- **Remaining full-frame images:** 35 images remain at area at least 0.99, all at 640 × 480. Keep and train on them normally, apply threshold 10, and flag `mask_status = full_frame`. Exclude them from analyses that require retinal-only `fov_*` measurements. Report overall and excluded results and watch the 640 × 480/source cue.
- **Code and tests:** added `src/fundus/features/fov_threshold.py` for corner statistics, threshold selection, mask profiling, control selection, rule evaluation, mask status, and production decisions. Added `tests/test_fov_threshold.py`; the focused suite passes 24 tests.
- **Notebook work:** added clear subheadings throughout `notebooks/03a_saturated_fov_exploration.ipynb`, including selection, methods, observations, interpretation, decision, handling, limitations, and next steps. Fixed the policy summary grouping and report path in the notebook.
- **Next:** inspect the two controls moved by more than 2 %; integrate `ft.preprocess_with_rule` into cache and metadata generation; rebuild and compare the cache; rerun `03c_cache_and_cue_test`; and test whether source/padding cues remain.

## 2026-12-21 — Frozen cache and cue-test tooling

- Added the frozen-cache implementation in `src/fundus/caching.py` and its CLI, `scripts/cache_preprocessed.py`. Train/validation are the defaults; each cache records the per-image threshold and mask status, and test caching requires explicit opt-in. The config also records the rule parameters and build settings.
- Added `src/fundus/size_planning.py` to estimate candidate-size coverage, upscaling, build time, disk use, memory, and relative compute.
- Added `src/fundus/cue_test.py` to profile cached images and evaluate residual grade/source cues with duplicate-group-aware cross-validation. Labels are used for evaluation only.
- Added synthetic fixtures and focused tests for the cache CLI, caching, size planning, and cue-test helpers. Updated the cache-and-cue notebook with a cache-building/checking section and a cue-test section.
- Updated the active preprocessing guide and project/notebook READMEs to describe the implementation and pending validation steps. No full official-data cache or cue-test result is recorded yet.
- **Next:** inspect the two controls affected by more than 2 %, run the focused tests and a dry run, integrate the rule into raw metadata generation, then build and verify the train/validation cache and record the cue-test results.
