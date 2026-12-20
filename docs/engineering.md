# Engineering decisions

Why the code is shaped the way it is. Each section names a decision, the reason, and
what it costs.

## One pipeline shape for three projects

Every project has the same eight stages: `download`, `clean`, `preprocess`, `eda`,
`baseline`, `train`, `evaluate`, `report`. Each one is a plain function `stage(cfg)` that
reads only what earlier stages wrote to disk and writes its own outputs.

- **Why**: any stage can be re-run alone (`medml ecg train --set train.lr=1e-3`) without
  repeating a 7.6 GB download or a 20-minute preprocessing step, and a reader who knows
  one project knows the layout of the other two.
- **Cost**: some disk space for intermediate files (`data/*/interim`, `data/*/processed`).

The CLI (`src/medml/cli.py`) is a registry of `"module:function"` strings, imported
lazily, so `medml --help` starts in a fraction of a second and does not import PyTorch.

## Shared core, project-specific edges

`medml.core` holds everything that is not specific to one modality: downloads, config
loading, the training loop, metrics with confidence intervals, plotting style and report
helpers. The project packages contain only what is truly about ECG, EEG or MRI.

The training loop (`core/training.py`) is under 200 lines, not a framework. It takes a
batch factory `train_batches(epoch)` and a `validate(model)` callback, so each project
keeps control over sampling (random crops for ECG, random-offset sequences for EEG,
tumour-oversampled slices for MRI) and over its own validation metric.

## Configuration

- Pydantic models with `extra="forbid"`: a misspelt key in a YAML file or a `--set`
  override is an error, not a silently ignored setting.
- YAML files in `configs/` hold the committed settings; `--set a.b=value` overrides any
  field from the command line (values parsed as YAML, so numbers, booleans, `null` and
  lists work).
- The fully resolved config is written next to every run (`artifacts/<project>/<run>/config.yaml`),
  and `medml <project> show-config` prints it without running anything.

## Data integrity

- **Downloads** are verified against published checksums (PhysioNet's `SHA256SUMS.txt`,
  a pinned MD5 and size for MSD), written to a `.part` file and renamed only once intact.
  A re-run checks what is there and fetches only what is missing or corrupt.
- **Large files** are fetched with parallel HTTP range requests. Completed chunks are
  recorded in a small JSON journal next to the `.part` file, so a dropped connection
  resumes instead of restarting a 7.6 GB transfer.
- **Archives** are unpacked with `tarfile`'s `data` filter, which refuses path traversal,
  absolute paths, links out of the target and device files.
- **Checkpoints** are loaded with `torch.load(weights_only=True)`, which refuses to
  unpickle arbitrary objects from a file someone else produced.

## Leakage control

The fastest way to publish an impressive and wrong medical ML result is to let one
patient appear on both sides of the split. Every split here is at the level of the
person:

| Project | Unit of split | How |
|---|---|---|
| ECG | patient | PTB-XL's official folds, which are patient-disjoint (checked in `clean`) |
| EEG | subject | both nights of a subject always in the same partition |
| MRI | scan (one per patient) | stratified on presence of enhancing tumour |

Beyond the split:

- normalisation statistics come from the training split only (ECG), or from the
  recording itself (EEG per night, MRI per scan), never from validation or test data;
- label vocabularies and decision thresholds are fitted on train and validation only;
- the test split is read once, in `evaluate`, after model selection is final.

## Honest evaluation

- **Baselines first.** Each project has a classical baseline trained and evaluated on the
  same split (gradient-boosted trees on hand-crafted features for ECG and EEG, FLAIR
  thresholding for MRI). The deep model's improvement is reported against it.
- **Confidence intervals.** Every headline number has a 95% bootstrap interval, resampled
  over patients, subjects or scans rather than over individual records, epochs or slices
  (`core/metrics.py`). Correlated samples resampled individually give intervals that are
  far too narrow.
- **Clinically meaningful units.** MRI predictions are mapped back to the original
  240 × 240 × 155 grid and scored there, against the original labels, not against labels
  resized to the model's resolution. The *resolution ceiling* (ground truth sent through
  the same resize round trip) is reported alongside, so the cost of working at 128 px is
  visible.
- **Literature comparisons are labelled.** Published numbers come from different splits,
  training budgets and sometimes test sets. The reports put them in a separate column,
  marked as not like-for-like.

## Running on modest hardware

The committed results were trained on a 4-core CPU with no GPU, three models at once.

- **Time budgets.** `train.max_minutes` caps a run. The learning-rate schedule (linear
  warm-up, then cosine decay) advances with whichever is further along, steps or
  wall-clock time, so a capped run still ends at a low learning rate instead of being
  cut off mid-schedule.
- **Thread pinning.** `train.threads` sets PyTorch's intra-op threads, so several runs
  can share a machine without oversubscribing it.
- **Compact intermediate formats.** EEG epochs and MRI slices are stored as float16
  `.npy` files. The EEG training split fits in memory (0.8 GB); the MRI slices are
  memory-mapped, so training reads only the slices it samples.

On a GPU, set `train.device=cuda`, drop `max_minutes` and raise the model size; see the
per-project docs.

## Reproducibility

- `uv.lock` pins every dependency; CI and the Docker image install with `--locked`.
- Seeds are set for Python, NumPy and PyTorch (`core/runtime.py`). CPU runs are
  repeatable for a fixed thread count; GPU kernels are not bit-exact by default.
- Every run directory holds the resolved config, `history.json` (per-epoch metrics),
  `run.json` (git revision, library versions, hardware, timings) and the best checkpoint.
- Reports are regenerated from those artifacts by `medml <project> report`, with no
  retraining. The committed `reports/` folder is exactly that output.

## Quality gates

- `ruff` for linting and formatting, `mypy --strict` on the package.
- `pytest` on synthetic data: no test downloads anything or needs a GPU, so the suite of
  70 tests runs in under a minute. Tests cover the parts where a silent bug would change
  results: checksum and resume logic, label mapping, patient-level splitting,
  normalisation, geometry round trips, metrics and their confidence intervals, and
  end-to-end inference for each project.
- The README's results tables and figures are generated from the committed reports by
  `medml readme`, and a test fails if the README and the reports disagree, so the results
  tables are never typed by hand.
- GitHub Actions runs lint, type checks and the tests on Python 3.12 and 3.13.
- `pre-commit` runs ruff and mypy locally before each commit.

One bug that the tests now guard against: the MRI validation Dice once indexed the slice
axis where it meant the region axis, so it scored three empty edge slices (Dice 1) instead
of the three tumour regions. It reported 0.98 after two epochs, which is far above what
any published model reaches. That number was the warning sign; the regression test
`test_scan_region_dice_scores_regions_not_slices` keeps it fixed.
