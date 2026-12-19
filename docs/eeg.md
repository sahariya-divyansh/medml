# EEG: sleep staging on Sleep-EDF

Classifies every 30 s epoch of an overnight recording into one of the five AASM sleep
stages (W, N1, N2, N3, REM) from a single EEG channel. A CNN reads each epoch, and a
bidirectional LSTM reads the sequence of epochs, the way a human scorer uses the
surrounding context.

Results are in [`reports/eeg/RESULTS.md`](../reports/eeg/RESULTS.md). This page covers
the data, every pipeline step and the model.

## Data card

| | |
|---|---|
| Dataset | Sleep-EDF Database Expanded 1.0.0, *Sleep Cassette* study (Kemp et al., 2000) |
| Source | PhysioNet open-data mirror on AWS, `physionet-open.s3.amazonaws.com/sleep-edfx/1.0.0` |
| Licence | Open Data Commons Attribution 1.0 (ODC-By) |
| Size used | 153 nights from 78 subjects (306 EDF files + subject table, ~7.6 GB) |
| Population | healthy adults aged 25-101 (median 57), 41 female / 37 male, recorded at home |
| Signal used | EEG Fpz-Cz, 100 Hz |
| Labels | hypnograms scored by trained technicians in 30 s epochs, Rechtschaffen & Kales rules |

This is the "Sleep-EDF-78" setting used in the literature. Subjects 13, 36 and 52 have
one night each instead of two, hence 153 nights rather than 156. Subject numbers run
from 0 to 82 with 39, 68, 69, 78 and 79 absent.

## Pipeline

```
medml eeg download -> clean -> preprocess -> eda -> baseline -> train -> evaluate -> report
```

### 1. Collect (`medml eeg download`)

- Lists the Sleep Cassette files from PhysioNet's `SHA256SUMS.txt` and fetches every
  `SC4*-PSG.edf` / `SC4*-Hypnogram.edf` pair plus `SC-subjects.xls` (age and sex) over 16
  parallel connections.
- Every file is checked against its published SHA-256, written to a `.part` name and
  renamed only once intact. Re-runs skip what is already there.
- `--set data.subjects=[0,1,2]` restricts the download (and everything after it) to a few
  subjects for a quick try.

### 2. Validate and clean (`medml eeg clean`)

Per night: pair the PSG with its hypnogram (their file suffixes differ, so pairing is by
subject and night), check the EDF header (channel present at 100 Hz), turn the
(onset, duration, stage) annotations into one label per 30 s epoch, and check every
annotation lies on the 30 s grid.

Label mapping from R&K to AASM:

| R&K | AASM |
|---|---|
| W | W |
| S1 | N1 |
| S2 | N2 |
| S3, S4 | N3 |
| R | REM |
| `?`, movement time | unscored (label -1, masked from loss and metrics) |

The cleaning funnel on the real data ([`data_quality.json`](../reports/eeg/data_quality.json)):

| Step | Epochs |
|---|---|
| Scored in the hypnograms (153 nights, 3,470 h) | 440,640 |
| Past the end of the signal (hypnogram runs longer than the EDF) | −24,216 |
| Wake more than 30 min before sleep onset or after final awakening | −219,492 |
| **Kept** | **195,469** |
| of which unscored/movement, kept in place but masked | 298 |

Recordings last 22.7 hours on average, so without trimming, wake would be over two
thirds of the data and accuracy would be inflated by trivially easy daytime wake. Keeping 30 minutes of wake on
either side of the sleep period is the convention used by the papers this project
compares against. Unscored epochs inside the window stay in place so that sequences
remain contiguous in time. All 153 nights passed every check.

Outputs: `data/eeg/interim/nights.parquet` (one row per night with subject, age, sex,
kept window and stage counts) and `data/eeg/interim/hypnograms/<night>.npy`.

### 3. Preprocess and split (`medml eeg preprocess`)

1. Load Fpz-Cz in microvolts.
2. Zero-phase FIR band-pass 0.3-35 Hz over the whole night, before cutting epochs, so
   there are no filter edge effects at epoch boundaries. This removes DC drift, sweat
   artefacts and high-frequency muscle and mains noise.
3. Cut the kept window into `(n_epochs, 1, 3000)` arrays.
4. Normalise each night by its own median and inter-quartile range, then clip at ±20.
   The median and IQR are robust to the large movement artefacts in sleep recordings.
   Per-night statistics remove amplitude differences between people (electrode
   impedance, skull thickness) and use nothing from other nights, so they leak nothing
   between splits.
5. Store as float16 (`<night>_x.npy`) with int8 labels (`<night>_y.npy`).

**Split by subject**, never by night or epoch: both nights of a person always land in
the same partition. A night-level split would let the model recognise the person rather
than the sleep stage and would overstate accuracy.

| Split | Subjects | Nights | Epochs |
|---|---|---|---|
| train | 54 | 107 | 134,376 |
| validation | 8 | 15 | 17,883 |
| test | 16 | 31 | 43,210 |

The subject lists are saved in [`reports/eeg/splits.json`](../reports/eeg/splits.json).

### 4. Exploratory analysis (`medml eeg eda`)

Figures in [`reports/eeg/figures`](../reports/eeg/figures):

- `eda_stage_counts.png`: class imbalance after cleaning. N2 35%, W 34%, REM 13%,
  N1 11%, N3 7%. This drives the macro-F1 model selection and the class weights.
- `eda_psd_by_stage.png`: the average Welch power spectrum per stage. This is the
  Fourier-transform view of the problem: delta power dominates N3, alpha marks relaxed
  wake, and the sigma bump at 12-15 Hz in N2 is sleep spindles. These are the features
  the baseline uses and the first convolution of the CNN has to learn.
- `eda_example_epochs.png`: one 30 s epoch per stage.
- `eda_hypnogram.png`: a whole night.
- `eda_transitions.png`: the stage-transition matrix. The chance of staying in the same
  stage for the next epoch is 95% for W, 91% for N2 and 94% for REM, but only 72% for
  N1. The stage sequence is highly structured, which is the case for a sequence model.

### 5. Baseline (`medml eeg baseline`)

Spectral features per epoch, computed with the Fourier transform (Welch PSD, 4 s Hann
windows, 50% overlap):

- log absolute and relative power in delta (0.5-4 Hz), theta (4-8), alpha (8-12),
  sigma (12-15) and beta (15-30), and the usual band ratios;
- 95% spectral edge frequency and spectral entropy;
- time-domain: standard deviation, Hjorth mobility and complexity, zero-crossing rate,
  skewness and kurtosis.

22 features per epoch, classified with `HistGradientBoostingClassifier` in two variants:
the epoch alone, and the epoch plus the features of the two epochs on either side (a
hand-made version of the context the LSTM learns).

### 6. Train (`medml eeg train`)

**Model** (1,284,997 parameters):

- *Epoch encoder* (after TinySleepNet): a first convolution with 64 filters, a 0.5 s
  kernel (50 samples) and stride 6, which acts as a learned filter bank over the sleep
  frequency bands; max-pool 8; three convolutions with kernel 8; max-pool 4; dropout 0.5.
  Each 30 s epoch becomes a 1,024-value feature vector.
- *Sequence model*: a bidirectional LSTM with 128 hidden units per direction over 20
  consecutive epochs (10 minutes), then a linear layer giving 5 logits per epoch.

**Training**

- Samples are runs of 20 consecutive epochs from one night. Each pass over the data
  starts the runs at a fresh random offset, so the model sees different context
  boundaries every time.
- Loss: cross-entropy, ignoring unscored epochs, with weight 1.5 on N1 and 1 elsewhere.
  N1 is rare and is the stage every published model scores worst.
- Optimiser: AdamW, lr 1e-3, weight decay 1e-3, warm-up then cosine decay, gradient
  clipping at 1.0, batch size 32 sequences (640 epochs).
- Model selection: validation macro-F1 after every pass, early stopping with
  patience 6, best checkpoint kept.

**Ablation** (`configs/eeg_cnn_only.yaml`): the same encoder with the LSTM removed,
classifying each epoch alone (107,141 parameters). Comparing it with the full model
measures what the sequence context adds.

### 7. Evaluate (`medml eeg evaluate`)

- Inference slides the 20-epoch window over each whole test night with 50% overlap and
  averages the class probabilities for every 30 s epoch, so every epoch gets context
  on both sides (except at the very start and end of the night).
- Metrics over all scored test epochs: accuracy, macro-F1 (the standard headline for this
  task) and Cohen's kappa, plus per-stage precision, recall and F1 and the confusion
  matrix.
- 95% confidence intervals: 1,000 bootstrap resamples of test **subjects** (16), not
  epochs. Epochs from one night are strongly correlated, and resampling them
  individually would give intervals that are far too narrow.
- Per-night accuracy is saved too, to show the spread between recordings.

### 8. Report (`medml eeg report`)

Writes `reports/eeg/RESULTS.md`, `metrics.json` and figures: training curves, the
confusion matrix, per-stage F1 for every model, and the predicted against the true
hypnogram for test nights.

### Inference

```bash
medml eeg predict path/to/SC4001E0-PSG.edf
```

Prints one stage per 30 s epoch for the whole recording. A new recording has no
hypnogram, so the sleep period used for normalisation in training is unknown. Inference
therefore runs twice: a first pass normalised over the whole file finds the sleep period,
and a second pass re-normalises over that window (plus 30 minutes of wake either side),
exactly as in training.

## Model card

- **Intended use**: research and education. It is not a medical device and must not be
  used to diagnose sleep disorders.
- **Training data**: healthy adults from one study, recorded at home with ambulatory
  equipment between 1987 and 1991. Performance on patients with sleep disorders, on
  children, or on other montages and amplifiers is unknown.
- **Inputs**: one EEG channel equivalent to Fpz-Cz, any sampling rate (resampled to
  100 Hz), a whole night or at least several hours. Short snippets do not work: the
  normalisation and the sequence model both need a night's worth of context.
- **Known limitations**: single channel (EOG and EMG would help N1 and REM); R&K labels
  converted to AASM rather than scored with AASM rules; one human scorer per night, while
  inter-scorer agreement on sleep staging is typically around 80%.

## References

- Kemp B. et al. *Analysis of a sleep-dependent neuronal feedback loop: the slow-wave
  microcontinuity of the EEG.* IEEE TBME 47(9), 2000.
- Goldberger A. et al. *PhysioBank, PhysioToolkit, and PhysioNet.* Circulation 101(23), 2000.
- Supratak A., Guo Y. *TinySleepNet: An Efficient Deep Learning Model for Sleep Stage
  Scoring based on Raw Single-Channel EEG.* EMBC 2020.
- Phan H. et al. *SleepTransformer: Automatic Sleep Staging with Interpretability and
  Uncertainty Quantification.* IEEE TBME 69(8), 2022.
  [arXiv:2105.11043](https://arxiv.org/abs/2105.11043)
- Gramfort A. et al. *MEG and EEG data analysis with MNE-Python.* Frontiers in
  Neuroscience 7, 2013.
