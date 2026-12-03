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
- Main result: metadata alone predicts the grade (CV QWK 0.698, validation 0.692); resolution alone gives 0.594 as a lookup table.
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
