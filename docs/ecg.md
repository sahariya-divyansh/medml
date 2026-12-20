# ECG: 12-lead diagnosis on PTB-XL

Multi-label classification of 10 s, 12-lead ECGs into the five PTB-XL diagnostic
super-classes, with a 1D residual network. The setup follows the PTB-XL benchmark
(Strodthoff et al., 2020), so the numbers can be read against published ones.

Results are in [`reports/ecg/RESULTS.md`](../reports/ecg/RESULTS.md). This page covers
the data, every pipeline step and the model.

## Data card

| | |
|---|---|
| Dataset | PTB-XL 1.0.3 (Wagner et al., 2020) |
| Source | PhysioNet open-data mirror on AWS, `physionet-open.s3.amazonaws.com/ptb-xl/1.0.3` |
| Licence | Creative Commons Attribution 4.0 |
| Size used | 21,799 records from 18,869 patients; 100 Hz waveforms only (~0.5 GB) |
| Signal | 12 standard leads, 10 s, millivolts |
| Labels | SCP-ECG statements annotated by up to two cardiologists, mapped to 5 super-classes |
| Demographics | median age 62; 11,354 male / 10,445 female records |

The five super-classes, with their prevalence in the training split:

| Label | Meaning | Train prevalence |
|---|---|---|
| NORM | normal ECG | 44.5% |
| MI | myocardial infarction | 25.6% |
| STTC | ST/T change | 24.5% |
| CD | conduction disturbance | 22.9% |
| HYP | hypertrophy | 12.4% |

A record can carry several labels: 24% of labelled records have two or more. NORM almost
never co-occurs with MI or HYP, while MI, STTC and CD co-occur often
([co-occurrence figure](../reports/ecg/figures/eda_label_cooccurrence.png)).

## Pipeline

```
medml ecg download -> clean -> preprocess -> eda -> baseline -> train -> evaluate -> report
```

### 1. Collect (`medml ecg download`)

- Fetches `ptbxl_database.csv`, `scp_statements.csv` and the `records100/` waveforms
  (21,799 `.hea`/`.dat` pairs, 43,602 files) over 32 parallel connections.
- Every file is checked against the SHA-256 in PhysioNet's `SHA256SUMS.txt`. Files are
  written to a `.part` name and renamed only after the check passes, so an interrupted
  run never leaves a half-written file that looks complete.
- A re-run skips files that are already present and intact.

### 2. Validate and clean (`medml ecg clean`)

The checks and what they found on the real data
([`data_quality.json`](../reports/ecg/data_quality.json)):

| Check | Result |
|---|---|
| Required columns present, `ecg_id` unique | pass |
| No patient in more than one stratification fold (leakage) | pass |
| Ages stored as 300 (anonymised over-89s) | 293 records, mapped to 90 |
| Heights outside 100-230 cm / weights outside 20-250 kg | set to missing |
| Records without any super-class label | 411 (cannot be used for this task) |
| Missing waveform files | 0 |
| Non-finite samples | 0 |
| Flat (disconnected) lead, std < 1 µV | 1 record |
| Amplitude over 20 mV | 1 record |

The 2 records failing waveform QC are both in the training folds and are excluded from
training only. Validation and test folds are never filtered, so test scores stay
comparable with the benchmark. The metadata's own noise flags (baseline drift, static and
burst noise, electrode problems) are kept as columns but not used to drop records: noisy
ECGs are part of real clinical data, and the benchmark keeps them.

Outputs: `data/ecg/interim/signals_100hz.npy` (all waveforms decoded once to float32,
21,799 × 12 × 1,000) and `data/ecg/interim/records.parquet` (one row per record with
labels, demographics, split and QC columns).

### 3. Preprocess and split (`medml ecg preprocess`)

- **Split**: the official `strat_fold` column: folds 1-8 train, 9 validation, 10 test.
  The folds are stratified by label and *by patient*, so no patient appears in two splits.
  Folds 9 and 10 contain only records whose labels a human checked, which is why the
  benchmark evaluates on them.
- **Label vocabulary** built from the training split only; labels with fewer than 10
  training examples would be dropped (none are, for the super-classes).
- **Standardisation**: each lead is z-scored with the training split's mean and standard
  deviation. The statistics are saved in `spec.json` and reused at inference.

| Split | Records |
|---|---|
| train (folds 1-8) | 17,082 |
| validation (fold 9) | 2,146 |
| test (fold 10) | 2,158 |

### 4. Exploratory analysis (`medml ecg eda`)

Figures in [`reports/ecg/figures`](../reports/ecg/figures):

- `eda_label_counts.png`: label imbalance. HYP is 3.6× rarer than NORM, so the loss is
  multi-label BCE, metrics are macro-averaged and decision thresholds are tuned per label.
- `eda_label_cooccurrence.png`: why this is multi-label, not multi-class.
- `eda_age_sex.png`: the age and sex distribution, which motivates the subgroup evaluation.
- `eda_example_ecgs.png`: a normal record and one with myocardial infarction, decoded,
  to check units and lead order.

Label prevalence is the same in train, validation and test to within 0.5 percentage
points, so the official split is balanced.

### 5. Baseline (`medml ecg baseline`)

A deep model is only worth its cost if it clearly beats a cheap, strong baseline on the
same split. The baseline computes 172 hand-crafted features per record:

- per lead: standard deviation, percentiles, skewness, kurtosis, zero-crossing rate and
  relative Welch power in 0.5-5, 5-15 and 15-40 Hz;
- rhythm, from R peaks detected on lead II with a Pan-Tompkins-style detector (band-pass,
  squared derivative, 120 ms moving integration, 300 ms refractory distance): heart rate,
  SDNN, RMSSD and beat count.

The R-peak detector was checked against PTB-XL's own rhythm labels: 99% of records
labelled sinus bradycardia come out under 60 bpm, 86% of sinus rhythm between 60 and
100 bpm, and 93% of sinus tachycardia over 100 bpm.

Then one `HistGradientBoostingClassifier` per label (one-vs-rest), with thresholds tuned
on validation exactly as for the network.

### 6. Train (`medml ecg train`)

**Model**: `resnet1d_wang`, the residual baseline of Wang et al. (2017) that the PTB-XL
benchmark found to be among its strongest single models: a kernel-7 convolutional stem,
three residual blocks (kernels 5 and 3) at width 128 with no down-sampling, concat
pooling (average + max over time) and a two-layer head with one logit per label.
440,069 parameters. An `xresnet1d` option
(bag-of-tricks ResNet with a down-sampling stem) is available with
`--set model.arch=xresnet1d`.

**Training**

- Input: random 2.5 s crops (250 samples) of each 10 s record. Every diagnostic
  statement applies to the whole record, so cropping is label-safe and acts as
  augmentation.
- Loss: binary cross-entropy over the five labels.
- Optimiser: AdamW with lr 3e-3, weight decay 0.01 (none on biases and norm layers),
  linear warm-up over the first 10% then cosine decay, gradient clipping at 1.0,
  batch size 128.
- Model selection: validation macro AUROC after every epoch; early stopping with
  patience 8; the best checkpoint is kept as `best.pt`.
- Time budget: `train.max_minutes` caps the run. The learning-rate schedule is driven by
  whichever is further along, steps or wall-clock time, so a capped run still ends with a
  fully decayed learning rate instead of being cut off mid-schedule.

### 7. Evaluate (`medml ecg evaluate`)

- The network slides a 2.5 s window over each 10 s record with a 1.25 s stride and
  averages the window probabilities.
- Per-label decision thresholds are chosen to maximise F1 on **validation**, frozen,
  and then applied to the test fold. The test fold is used once.
- Metrics: macro AUROC (the benchmark's primary metric), macro F1, and per label AUROC,
  average precision, precision, recall (sensitivity), specificity and F1.
- 95% confidence intervals: 1,000 bootstrap resamples of test **patients**, not records.
  The test fold has 2,158 records from 1,877 patients, and recordings of one patient are
  not independent.
- Subgroups: macro AUROC by sex and by age band (<40, 40-59, 60-74, 75+), to check that
  performance holds across groups.

### 8. Report (`medml ecg report`)

Writes `reports/ecg/RESULTS.md`, `metrics.json` and figures: training curves, per-label
ROC curves on test, and a comparison against the baseline and the published benchmark
numbers.

### Inference

```bash
medml ecg predict data/ecg/raw/records100/21000/21837_lr.hea
```

Prints one probability per super-class. The record is resampled to 100 Hz if needed, then
the saved training standardisation and the same sliding window as in evaluation are
applied. The F1-tuned thresholds for turning probabilities into labels are in
`artifacts/ecg/resnet1d_wang/metrics_test.json`.

## Model card

- **Intended use**: research and education. Shows how a multi-label ECG classifier is
  built and evaluated; it is not a medical device and must not be used for diagnosis.
- **Training data**: PTB-XL folds 1-8, 12-lead resting ECGs recorded in Germany between
  1989 and 1996 on Schiller devices. Performance on other populations, devices,
  ambulatory or single-lead ECGs is unknown.
- **Inputs**: 12 leads in the order I, II, III, aVR, aVL, aVF, V1-V6, in millivolts. The
  model runs at 100 Hz; `predict` resamples other rates.
- **Known limitations**: labels come from the original ECG reports; 16,056 of the 21,799
  records were validated by a human, and the rest (all in the training folds) carry
  automatically generated reports. The
  super-class task merges heterogeneous diagnoses (for example, every conduction
  disturbance into CD).

## References

- Wagner P. et al. *PTB-XL, a large publicly available electrocardiography dataset.*
  Scientific Data 7, 154 (2020).
- Strodthoff N., Wagner P., Schaeffter T., Samek W. *Deep Learning for ECG Analysis:
  Benchmarks and Insights from PTB-XL.* IEEE JBHI 25(5), 2021.
  [arXiv:2004.13701](https://arxiv.org/abs/2004.13701)
- Wang Z., Yan W., Oates T. *Time series classification from scratch with deep neural
  networks: A strong baseline.* IJCNN 2017.
- Pan J., Tompkins W. J. *A real-time QRS detection algorithm.* IEEE TBME 32(3), 1985.
